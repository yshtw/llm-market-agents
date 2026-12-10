#!/usr/bin/env python3
"""LoRA SFT of Qwen3.5-4B on rendered market examples (plain PEFT + transformers, own loop).

    python -m training.train.sft --config training/configs/sft_smoke.yaml \
        [--set lr=1e-4 --set epochs=2 ...] [--train path --val path --out dir]

Text = tokenizer.apply_chat_template(messages + [target], tools=tools, enable_thinking=cfg)
exactly as vLLM renders the agent's prompt (training/train/chat.py); the loss covers only the
generated part (tool call [+ reasoning], `<|im_end|>` included), weighted per example
(`meta.weight`, e.g. down-weighted `wait`). Over `max_len`, the oldest history turns are
dropped whole, as the engine does on context overflow.

Efficiency: bf16 weights, gradient checkpointing, logits computed only at supervised
positions (a 20k-token prompt would otherwise need ~10 GB of logits), length-sorted
micro-batches under a token budget, gradient accumulation. flash-linear-attention /
causal-conv1d kernels are used by transformers automatically when installed.

Output: <out>/adapter/ (final), <out>/best/ (best val loss, if save_best), train_log.jsonl,
train_meta.json (config, data hashes, code hash, seed, wall time, peak VRAM, throughput).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train import chat  # noqa: E402

TARGET_MODULES = (r"model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                  r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")

DEFAULTS: dict[str, Any] = {
    "base_model": "Qwen/Qwen3.5-4B",      # HF id or local path
    "base_model_name": "Qwen/Qwen3.5-4B",  # written into adapter_config.json
    "train": None, "val": None, "out": None,
    "thinking": False,
    "max_len": 24576,
    "r": 32, "alpha": 64, "dropout": 0.05, "target_modules": TARGET_MODULES,
    # Adapt only decoder layers >= layers_from (0 = all). Backward then stops at that layer,
    # which saves compute and activation memory on long prompts.
    "layers_from": 0, "num_layers": 32,
    "lr": 1e-4, "weight_decay": 0.0, "warmup": 0.05, "schedule": "cosine",  # cosine|linear|constant
    "epochs": 1, "max_steps": None,
    "batch_tokens": 24576,               # padded tokens per micro-batch
    "grad_accum": 8,                     # micro-batches per optimizer step
    "max_grad_norm": 1.0,
    "wait_weight": None,                 # override meta.weight for wait targets
    "seed": 0,
    "eval_every": 50, "eval_limit": None, "log_every": 1,
    "save_best": True,
    "grad_checkpointing": True,
    "attn_implementation": "sdpa",
    "limit_train": None,                 # first N examples (smoke runs)
    # Warm start: continue training this LoRA adapter (same weights, fresh optimizer)
    # instead of a new one; r/alpha/target_modules then come from its adapter_config.json.
    "init_adapter": None,
}


# --------------------------------------------------------------------------- config ---

def load_config(path: Optional[str], sets: list[str], cli: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(data) - set(DEFAULTS)
        if unknown:
            raise SystemExit(f"unknown config keys: {sorted(unknown)}")
        cfg.update(data)
    for s in sets:
        k, v = s.split("=", 1)
        if k not in DEFAULTS:
            raise SystemExit(f"unknown key {k}")
        cfg[k] = yaml.safe_load(v)
    cfg.update({k: v for k, v in cli.items() if v is not None})
    if cfg["r"] > 32:
        raise SystemExit("r must be <= 32 for a valid submission")
    return cfg


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "training/train").glob("*.py")) + sorted((ROOT / "training/data").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- data ---

def read_jsonl(path: str | Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    """All examples, or `limit` of them spread evenly over the file (roles, markets)."""
    with open(path, encoding="utf-8") as fh:
        out = [json.loads(line) for line in fh if line.strip()]
    if limit and len(out) > limit:
        out = [out[int(i * len(out) / limit)] for i in range(limit)]
    return out


def example_weight(ex: dict[str, Any], cfg: dict[str, Any]) -> float:
    w = float(ex.get("meta", {}).get("weight", 1.0))
    if cfg.get("wait_weight") is not None and ex["target"]["tool_calls"][0]["function"]["name"] == "wait":
        w = float(cfg["wait_weight"])
    return w


def encode_all(tok: Any, exs: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out, info = [], {"dropped_too_long": 0, "history_cut": 0}
    for ex in exs:
        enc = chat.encode_example(tok, ex, cfg["thinking"], cfg["max_len"])
        if enc is None:
            info["dropped_too_long"] += 1
            continue
        info["history_cut"] += enc["dropped_turns"] > 0
        out.append({"input_ids": enc["input_ids"], "n_prompt": enc["n_prompt"],
                    "weight": example_weight(ex, cfg), "id": ex["id"]})
    return out, info


def micro_batches(items: list[dict[str, Any]], budget: int, rng: random.Random) -> list[list[int]]:
    """Length-sorted micro-batches whose padded size (n x longest) stays within `budget`
    (a single longer example gets a batch of its own); batch order shuffled."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))
    batches, cur, longest = [], [], 0
    for i in order:
        n = len(items[i]["input_ids"])
        if cur and max(longest, n) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------- model ---

def build_model(cfg: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], dtype=torch.bfloat16,
                                                 attn_implementation=cfg["attn_implementation"])
    model.config.use_cache = False
    if cfg["grad_checkpointing"]:
        # non-reentrant checkpointing needs no grad on the inputs, so layers below the first
        # adapted one build no graph at all
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if cfg.get("init_adapter"):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(cfg["init_adapter"]), is_trainable=True)
        print(f"warm start from {cfg['init_adapter']}", flush=True)
        return tok, model
    lcfg = LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                      target_modules=target_regex(cfg), bias="none", task_type="CAUSAL_LM",
                      use_dora=False, use_rslora=False)
    model = get_peft_model(model, lcfg)
    return tok, model


def target_regex(cfg: dict[str, Any]) -> str:
    k = int(cfg.get("layers_from") or 0)
    if not k:
        return cfg["target_modules"]
    layers = "|".join(str(i) for i in range(k, int(cfg["num_layers"])))
    return cfg["target_modules"].replace(r"\d+", f"(?:{layers})", 1)


def causal_lm(model: Any) -> Any:
    """The wrapped Qwen3_5ForCausalLM inside the PEFT model."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def batch_loss(model: Any, items: list[dict[str, Any]], device: Any) -> tuple[Any, float, int]:
    """Sum over supervised tokens of weight x CE (and the weighted token count). Logits are
    computed only where a label exists."""
    import torch
    import torch.nn.functional as F
    lm = causal_lm(model)
    L = max(len(it["input_ids"]) for it in items)
    pad = 0
    ids = torch.full((len(items), L), pad, dtype=torch.long)
    mask = torch.zeros((len(items), L), dtype=torch.long)
    for b, it in enumerate(items):
        n = len(it["input_ids"])
        ids[b, :n] = torch.tensor(it["input_ids"])
        mask[b, :n] = 1
    ids, mask = ids.to(device), mask.to(device)
    hidden = lm.model(input_ids=ids, attention_mask=mask).last_hidden_state
    rows, cols, labels, weights = [], [], [], []
    for b, it in enumerate(items):
        n, p = len(it["input_ids"]), it["n_prompt"]
        pos = list(range(p - 1, n - 1))                  # position t predicts token t + 1
        rows += [b] * len(pos)
        cols += pos
        labels += it["input_ids"][p:n]
        weights += [it["weight"]] * len(pos)
    h = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
    logits = lm.lm_head(h).float()
    ce = F.cross_entropy(logits, torch.tensor(labels, device=device), reduction="none")
    w = torch.tensor(weights, device=device, dtype=ce.dtype)
    return (ce * w).sum(), float(w.sum().item()), len(labels)


def lr_at(step: int, total: int, cfg: dict[str, Any]) -> float:
    warm = int(cfg["warmup"] * total) if cfg["warmup"] < 1 else int(cfg["warmup"])
    if step < warm:
        return cfg["lr"] * (step + 1) / max(1, warm)
    if cfg["schedule"] == "constant":
        return cfg["lr"]
    frac = (step - warm) / max(1, total - warm)
    if cfg["schedule"] == "linear":
        return cfg["lr"] * max(0.0, 1 - frac)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))


def evaluate(model: Any, items: list[dict[str, Any]], budget: int, device: Any) -> Optional[float]:
    import torch
    if not items:
        return None
    model.eval()
    tot, wsum = 0.0, 0.0
    with torch.no_grad():
        for mb in micro_batches(items, budget, random.Random(0)):
            loss, w, _ = batch_loss(model, [items[i] for i in mb], device)
            tot += float(loss.item())
            wsum += w
    model.train()
    return tot / max(wsum, 1e-9)


def save_adapter(model: Any, path: Path, cfg: dict[str, Any]) -> None:
    model.save_pretrained(str(path))
    f = path / "adapter_config.json"
    c = json.loads(f.read_text())
    c["base_model_name_or_path"] = cfg["base_model_name"]
    c["inference_mode"] = True
    f.write_text(json.dumps(c, indent=2))
    for extra in ("README.md",):
        (path / extra).unlink(missing_ok=True)


# ----------------------------------------------------------------------------- main ---

def train(cfg: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kernels = {}
    for mod in ("fla", "causal_conv1d", "flash_attn"):
        try:
            __import__(mod)
            kernels[mod] = True
        except Exception:                                  # noqa: BLE001
            kernels[mod] = False
    tok, model = build_model(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ex = read_jsonl(cfg["train"], cfg["limit_train"])
    val_ex = read_jsonl(cfg["val"], cfg["eval_limit"]) if cfg.get("val") and Path(cfg["val"]).exists() else []
    train_items, tinfo = encode_all(tok, train_ex, cfg)
    val_items, vinfo = encode_all(tok, val_ex, cfg)
    print(f"train {len(train_items)} ({tinfo}), val {len(val_items)} ({vinfo}), "
          f"trainable params {trainable / 1e6:.1f}M, kernels {kernels}", flush=True)

    if not train_items:
        raise SystemExit("no training example fits max_len")
    rng = random.Random(cfg["seed"])
    epochs_batches = [micro_batches(train_items, cfg["batch_tokens"], rng) for _ in range(int(cfg["epochs"]))]
    steps_per_epoch = math.ceil(len(epochs_batches[0]) / cfg["grad_accum"])
    total = cfg["max_steps"] or steps_per_epoch * int(cfg["epochs"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999))
    log_f = (out / "train_log.jsonl").open("w", encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step, best, tokens_seen, sup_seen = 0, None, 0, 0
    train_t = time.time()
    first_val = evaluate(model, val_items, cfg["batch_tokens"], device)
    log_f.write(json.dumps({"step": 0, "val_loss": first_val}) + "\n")
    print(f"step 0 val_loss {first_val}", flush=True)
    if cfg["save_best"] and cfg.get("init_adapter") and first_val is not None:
        # warm start: the starting adapter is the baseline, so best/ is never worse than it
        best = first_val
        save_adapter(model, out / "best", cfg)
    done = False
    for ep, batches in enumerate(epochs_batches):
        for s in range(0, len(batches), cfg["grad_accum"]):
            group = batches[s:s + cfg["grad_accum"]]
            st = time.time()
            wtot = sum(train_items[i]["weight"] * (len(train_items[i]["input_ids"]) - train_items[i]["n_prompt"])
                       for mb in group for i in mb)
            loss_sum, ntok, nsup = 0.0, 0, 0
            for mb in group:
                its = [train_items[i] for i in mb]
                loss, _, k = batch_loss(model, its, device)
                (loss / max(wtot, 1e-9)).backward()
                loss_sum += float(loss.item())
                ntok += sum(len(it["input_ids"]) for it in its)
                nsup += k
            gnorm = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, cfg)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            dt = time.time() - st
            tokens_seen += ntok
            sup_seen += nsup
            row = {"step": step, "epoch": ep, "loss": loss_sum / max(wtot, 1e-9), "lr": opt.param_groups[0]["lr"],
                   "grad_norm": float(gnorm), "tokens": ntok, "sup_tokens": nsup, "step_s": round(dt, 2),
                   "tok_per_s": round(ntok / dt, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None}
            if step % cfg["eval_every"] == 0 or step == total:
                row["val_loss"] = evaluate(model, val_items, cfg["batch_tokens"], device)
                if cfg["save_best"] and row["val_loss"] is not None and (best is None or row["val_loss"] < best):
                    best = row["val_loss"]
                    save_adapter(model, out / "best", cfg)
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            if step % cfg["log_every"] == 0 or "val_loss" in row:
                print(json.dumps(row), flush=True)
            if step >= total:
                done = True
                break
        if done:
            break
    train_s = time.time() - train_t
    save_adapter(model, out / "adapter", cfg)
    meta = {"config": cfg, "data": {"train": str(cfg["train"]), "train_sha": file_hash(Path(cfg["train"])),
                                    "val": str(cfg.get("val")), "val_sha": file_hash(Path(cfg["val"])) if val_ex else None,
                                    "train_examples": len(train_items), "val_examples": len(val_items),
                                    "encode_info": {"train": tinfo, "val": vinfo}},
            "code_sha": code_hash(), "seed": cfg["seed"], "steps": step, "kernels": kernels,
            "trainable_params": trainable, "wall_s": round(time.time() - t0, 1),
            "train_s": round(train_s, 1), "tokens_seen": tokens_seen, "sup_tokens_seen": sup_seen,
            "tok_per_s": round(tokens_seen / max(train_s, 1e-9), 1),
            "s_per_step": round(train_s / max(step, 1), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "val_loss_first": first_val, "best_val_loss": best,
            "torch": torch.__version__}
    try:
        import peft
        import transformers
        meta["transformers"], meta["peft"] = transformers.__version__, peft.__version__
    except Exception:                                      # noqa: BLE001
        pass
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("steps", "wall_s", "tok_per_s", "s_per_step", "peak_vram_gb",
                                           "val_loss_first", "best_val_loss")}), flush=True)
    return meta


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", default=[], help="key=value (YAML value)")
    ap.add_argument("--train"), ap.add_argument("--val"), ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set, {"train": a.train, "val": a.val, "out": a.out})
    for k in ("train", "out"):
        if not cfg.get(k):
            raise SystemExit(f"{k} is required")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
