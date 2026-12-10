#!/usr/bin/env python3
"""Offline pre-check of a (LoRA-adapted) model on rendered examples, with HF generate.

    python -m training.train.eval_offline --data val.jsonl [--adapter out/adapter] \
        [--limit 50] [--samples 3] [--thinking] [--out eval.json]

For each example the prompt is rendered exactly as vLLM would (training/train/chat.py), the
model decodes greedily (and optionally `--samples` times at T=0.7 / top_p=0.95), and the
reply is parsed like vLLM's qwen3 reasoning parser + qwen3_coder tool parser. Reported:
tool-name accuracy; exact-argument match per tool (without private_state; and with prices
compared within a tolerance); parse failures (the reply must hold exactly one call to a tool
of the example's role, with its required and no unknown arguments); mean generated tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train import chat  # noqa: E402

PRICE_KEYS = ("price",)


def validate(calls: list[tuple[str, dict[str, Any]]], tools: list[dict[str, Any]]) -> Optional[str]:
    """None if the reply is exactly one valid call for these tools, else the reason."""
    if len(calls) != 1:
        return "no_call" if not calls else "several_calls"
    name, args = calls[0]
    fn = next((t["function"] for t in tools if t["function"]["name"] == name), None)
    if fn is None:
        return "unknown_tool"
    params = fn["parameters"]
    if set(args) - set(params["properties"]):
        return "unknown_args"
    if [k for k in params["required"] if k not in args]:
        return "missing_args"
    return None


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def score_reply(gen: str, ex: dict[str, Any], price_tol: float) -> dict[str, Any]:
    _, rest = chat.split_reasoning(gen.split(chat.IM_END)[0])
    _, calls = chat.parse_tool_calls(rest, ex["tools"])
    tgt = ex["target"]["tool_calls"][0]["function"]
    t_name, t_args = tgt["name"], json.loads(tgt["arguments"])
    bad = validate(calls, ex["tools"])
    out = {"tool": t_name, "parse_error": bad, "pred_tool": calls[0][0] if calls else None}
    if bad:
        out.update(name_ok=bool(calls) and calls[0][0] == t_name, args_exact=False, args_tol=False,
                   args_with_state=False)
        return out
    name, args = calls[0]
    a = {k: v for k, v in args.items() if k != "private_state"}
    t = {k: v for k, v in t_args.items() if k != "private_state"}
    exact = name == t_name and set(a) == set(t) and all(_eq(a[k], t[k]) for k in t)
    tol = name == t_name and set(a) == set(t) and all(
        (abs(float(a[k]) - float(t[k])) <= max(0.01, price_tol * float(t[k])))
        if k in PRICE_KEYS and isinstance(a[k], (int, float)) and isinstance(t[k], (int, float))
        else _eq(a[k], t[k]) for k in t)
    out.update(name_ok=name == t_name, args_exact=exact, args_tol=tol,
               args_with_state=exact and args.get("private_state") == t_args.get("private_state"),
               pred_key=f"{name}:{json.dumps(a, sort_keys=True, ensure_ascii=False)}",
               tgt_key=f"{t_name}:{json.dumps(t, sort_keys=True, ensure_ascii=False)}")
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}
    per_tool: dict[str, list] = defaultdict(list)
    per_mode: dict[str, list] = defaultdict(list)
    for r in rows:
        per_tool[r["tool"]].append(r)
        if r.get("mode_tag"):
            per_mode[r["mode_tag"]].append(r)
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None     # noqa: E731
    out = {
        "n": n,
        "tool_name_acc": mean([r["name_ok"] for r in rows]),
        "args_exact": mean([r["args_exact"] for r in rows]),
        "args_price_tol": mean([r["args_tol"] for r in rows]),
        "args_exact_with_private_state": mean([r["args_with_state"] for r in rows]),
        "parse_failure_rate": mean([r["parse_error"] is not None for r in rows]),
        "parse_errors": dict(Counter(r["parse_error"] for r in rows if r["parse_error"])),
        "mean_gen_tokens": mean([r["gen_tokens"] for r in rows]),
        "per_tool": {k: {"n": len(v), "name_acc": mean([r["name_ok"] for r in v]),
                         "args_exact": mean([r["args_exact"] for r in v]),
                         "args_price_tol": mean([r["args_tol"] for r in v])}
                     for k, v in sorted(per_tool.items())},
        "confusion": dict(Counter(f"{r['tool']}->{r['pred_tool']}" for r in rows if not r["name_ok"])),
    }
    if per_mode:
        out["per_mode"] = {
            k: {"n": len(v), "name_acc": mean([r["name_ok"] for r in v]),
                "args_exact": mean([r["args_exact"] for r in v]),
                "parse_failure_rate": mean([r["parse_error"] is not None for r in v])}
            for k, v in sorted(per_mode.items())
        }
        # Counterfactual steering check on paired states (same example id, different mode_tags)
        by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            if r.get("id") and r.get("mode_tag"):
                by_id[r["id"]][r["mode_tag"]] = r
        pairs = diverged = both_exact = 0
        for mdict in by_id.values():
            tags = sorted(mdict)
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    ra, rb = mdict[tags[i]], mdict[tags[j]]
                    if ra.get("tgt_key") and rb.get("tgt_key") and ra["tgt_key"] != rb["tgt_key"]:
                        pairs += 1
                        if ra.get("pred_key") and rb.get("pred_key") and ra["pred_key"] != rb["pred_key"]:
                            diverged += 1
                        if ra["args_exact"] and rb["args_exact"]:
                            both_exact += 1
        if pairs:
            out["steering"] = {
                "divergent_target_pairs": pairs,
                "pred_diverge_rate": round(diverged / pairs, 4),
                "both_exact_rate": round(both_exact / pairs, 4),
            }
    return out


def select_examples(exs: list[dict[str, Any]], limit: Optional[int]) -> list[dict[str, Any]]:
    """Select up to `limit` examples spread evenly over the file. When paired `mode_tag`
    examples exist, keep complete `id` groups together so counterfactual steering metrics
    have full cross-mode pairs."""
    if not limit or len(exs) <= limit:
        return exs
    has_modes = any((e.get("meta") or {}).get("mode_tag") for e in exs)
    if has_modes:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        order: list[str] = []
        for e in exs:
            gid = e.get("id")
            if gid not in groups:
                order.append(gid)
            groups[gid].append(e)
        if any(len(v) > 1 for v in groups.values()):
            avg_k = max(1, round(len(exs) / len(order)))
            n_g = max(1, limit // avg_k)
            picked = order if len(order) <= n_g else [order[int(i * len(order) / n_g)] for i in range(n_g)]
            return [e for gid in picked for e in groups[gid]]
    return [exs[int(i * len(exs) / limit)] for i in range(limit)]


def main(argv: Optional[list[str]] = None) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--samples", type=int, default=0, help="extra samples at T=0.7 / top_p=0.95")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--price-tol", type=float, default=0.02)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    with open(a.data, encoding="utf-8") as fh:
        exs = [json.loads(line) for line in fh if line.strip()]
    exs = select_examples(exs, a.limit)
    eos = tok.convert_tokens_to_ids(chat.IM_END)
    greedy, sampled, t0 = [], [], time.time()
    for i, ex in enumerate(exs):
        prompt = chat.prompt_text(tok, ex["messages"], ex["tools"], a.thinking)
        ids = torch.tensor([chat.ids(tok, prompt)], device=device)
        runs = [("greedy", dict(do_sample=False))] + [
            ("sample", dict(do_sample=True, temperature=0.7, top_p=0.95))] * a.samples
        for kind, kw in runs:
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=a.max_new_tokens, eos_token_id=eos,
                                     pad_token_id=tok.pad_token_id, **kw)
            new = out[0, ids.shape[1]:].tolist()
            gen = tok.decode(new, skip_special_tokens=False)
            row = score_reply(gen, ex, a.price_tol)
            row.update(id=ex["id"], gen_tokens=len(new), text=gen[:600],
                       mode_tag=(ex.get("meta") or {}).get("mode_tag"))
            (greedy if kind == "greedy" else sampled).append(row)
        if i % 5 == 0 or i == len(exs) - 1:
            print(f"{i + 1}/{len(exs)} {time.time() - t0:.0f}s greedy {summarize(greedy)['tool_name_acc']}",
                  flush=True)
    res = {"data": a.data, "adapter": a.adapter, "thinking": a.thinking, "seconds": round(time.time() - t0, 1),
           "greedy": summarize(greedy), "sampled": summarize(sampled) if a.samples else None}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({**res, "rows": greedy + sampled}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
