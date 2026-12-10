"""SFT loop pieces on a tiny random Qwen3.5 text model (CPU): LoRA targets, masked loss,
batching, schedule, adapter export checks. Skipped without torch / peft."""

from __future__ import annotations

import json
import random
import re

import pytest

from training.train import export, sft

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")


def tiny_model():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                            linear_value_head_dim=16, layer_types=["linear_attention"] * 3 + ["full_attention"],
                            full_attention_interval=4, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).float()
    lcfg = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=sft.TARGET_MODULES,
                           bias="none", task_type="CAUSAL_LM")
    return peft.get_peft_model(model, lcfg)


def test_lora_targets_language_layers_only():
    model = tiny_model()
    names = [n for n, _ in model.named_modules() if n.endswith("lora_A")]
    kinds = {re.sub(r".*layers\.\d+\.", "", n).rsplit(".lora_A", 1)[0] for n in names}
    assert kinds == {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
    assert not any("embed" in n or "lm_head" in n for n in names)
    assert all(p.requires_grad == ("lora_" in n) for n, p in model.named_parameters())


def test_masked_loss_matches_full_logits():
    model = tiny_model()
    model.eval()
    rng = random.Random(0)
    items = [{"input_ids": [rng.randrange(128) for _ in range(n)], "n_prompt": p, "weight": w}
             for n, p, w in ((20, 15, 1.0), (13, 9, 0.5))]
    loss, wsum, k = sft.batch_loss(model, items, torch.device("cpu"))
    ref, refw = 0.0, 0.0
    for it in items:
        ids = torch.tensor([it["input_ids"]])
        logits = model(input_ids=ids).logits[0].float()
        p = it["n_prompt"]
        ce = torch.nn.functional.cross_entropy(logits[p - 1:-1], ids[0, p:], reduction="sum")
        ref += it["weight"] * float(ce)
        refw += it["weight"] * (len(it["input_ids"]) - p)
    assert k == 5 + 4 and abs(wsum - refw) < 1e-6
    assert abs(float(loss) - ref) < 1e-3 * max(1.0, ref)


def test_micro_batches_respect_budget():
    items = [{"input_ids": [0] * n} for n in (100, 3000, 120, 2900, 5000, 90, 7000)]
    mbs = sft.micro_batches(items, 6000, random.Random(0))
    assert sorted(i for mb in mbs for i in mb) == list(range(len(items)))
    for mb in mbs:
        assert len(mb) == 1 or max(len(items[i]["input_ids"]) for i in mb) * len(mb) <= 6000


def test_lr_schedule():
    cfg = {**sft.DEFAULTS, "lr": 1.0, "warmup": 10, "schedule": "cosine"}
    lrs = [sft.lr_at(s, 100, cfg) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0) and lrs[-1] < 0.01


def test_config_overrides(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("r: 16\nlr: 0.001\n")
    cfg = sft.load_config(str(f), ["epochs=3", "wait_weight=0.2"], {"train": "x"})
    assert (cfg["r"], cfg["lr"], cfg["epochs"], cfg["wait_weight"], cfg["train"]) == (16, 0.001, 3, 0.2, "x")
    with pytest.raises(SystemExit):
        sft.load_config(None, ["r=64"], {})


def test_saved_adapter_passes_export_checks(tmp_path):
    model = tiny_model()
    sft.save_adapter(model, tmp_path / "adapter", {"base_model_name": "Qwen/Qwen3.5-4B"})
    cfg = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3.5-4B" and not cfg["use_dora"]
    assert not cfg.get("modules_to_save")
    errors, _ = export.check(tmp_path / "adapter", "seller")
    assert errors == []


def test_layers_from_limits_lora_and_backward():
    from transformers import Qwen3_5ForCausalLM
    regex = sft.target_regex({**sft.DEFAULTS, "layers_from": 2, "num_layers": 4})
    model = tiny_model()                                     # all layers, for reference names
    all_names = {n for n, _ in model.named_modules() if n.endswith("lora_A")}
    cfg = model.get_base_model().config
    torch.manual_seed(0)
    fresh = Qwen3_5ForCausalLM(cfg).float()
    fresh.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    part = peft.get_peft_model(fresh, peft.LoraConfig(r=4, lora_alpha=8, target_modules=regex,
                                                      task_type="CAUSAL_LM"))
    names = {n for n, _ in part.named_modules() if n.endswith("lora_A")}
    assert names and names < all_names
    assert all(re.search(r"layers\.(2|3)\.", n) for n in names)
    part.train()
    items = [{"input_ids": list(range(1, 30)), "n_prompt": 20, "weight": 1.0}]
    loss, _, _ = sft.batch_loss(part, items, torch.device("cpu"))
    loss.backward()
    grads = [p.grad for n, p in part.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None for g in grads)
