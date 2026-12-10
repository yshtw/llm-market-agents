"""Tests for paired multi-mode persona/dataset CLI (modes.py) and eval_offline steering metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data import modes as M  # noqa: E402
from training.train import eval_offline as EO  # noqa: E402


def _sample_spec() -> dict:
    return {
        "role": "buyer",
        "modes": [
            {"name": "fast", "tag": "RACE_FAST",
             "theta": {"expect_frac": 1.0, "crowd": 0.0, "p_low": 0.05, "tie_band": 0.0, "haggle": False}},
            {"name": "crowd", "tag": "RACE_CROWD",
             "theta": {"expect_frac": 1.0, "crowd": 0.5, "p_low": 0.05, "tie_band": 0.0, "haggle": False}},
            {"name": "safe", "tag": "QUALITY_SAFE",
             "theta": {"expect_frac": 1.0, "crowd": 0.5, "p_low": 0.25, "tie_band": 0.0}},
        ],
    }


def test_write_and_check_personas_roundtrip(tmp_path: Path):
    spec = _sample_spec()
    cfg = tmp_path / "modes.yaml"
    cfg.write_text(yaml.safe_dump(spec), encoding="utf-8")
    loaded = M.load_spec(cfg)

    agent_dir = tmp_path / "buyer"
    written = M.write_personas(loaded, agent_dir)
    assert [p.name for p in written] == ["persona_1.md", "persona_2.md", "persona_3.md"]
    assert M.check_personas(loaded, agent_dir) == []

    # Verify salient mode tag at line 1 of each file
    assert (agent_dir / "persona_1.md").read_text(encoding="utf-8").splitlines()[0] == "STRATEGY MODE: RACE_FAST"
    assert (agent_dir / "persona_2.md").read_text(encoding="utf-8").splitlines()[0] == "STRATEGY MODE: RACE_CROWD"
    assert (agent_dir / "persona_3.md").read_text(encoding="utf-8").splitlines()[0] == "STRATEGY MODE: QUALITY_SAFE"

    # Mutating a single character must be caught
    p2 = agent_dir / "persona_2.md"
    p2.write_text(p2.read_text(encoding="utf-8").replace("RACE_CROWD", "RACE_CROWDS"), encoding="utf-8")
    errs = M.check_personas(loaded, agent_dir)
    assert len(errs) == 1 and "persona_2.md" in errs[0]


def test_counterfactual_stats_and_eval_offline_steering():
    def mk_ex(ex_id: str, mode: str, tool: str, args: dict) -> dict:
        return {
            "id": ex_id,
            "target": {"tool_calls": [{"function": {"name": tool, "arguments": json.dumps(args)}}]},
            "meta": {"mode_tag": mode},
        }

    rows = [
        # State s1: FAST buys p1, SAFE waits (divergent)
        mk_ex("s1", "FAST", "buy_listed", {"product_id": "p1", "seller_id": "s1", "qty": 1, "private_state": "a"}),
        mk_ex("s1", "SAFE", "wait", {"private_state": "b"}),
        # State s2: both buy p2 (identical)
        mk_ex("s2", "FAST", "buy_listed", {"product_id": "p2", "seller_id": "s1", "qty": 1, "private_state": "a"}),
        mk_ex("s2", "SAFE", "buy_listed", {"product_id": "p2", "seller_id": "s1", "qty": 1, "private_state": "c"}),
    ]
    cf = M.counterfactual_stats(rows)
    assert cf["unique_states"] == 2
    assert cf["fully_paired_states"] == 2
    assert cf["any_mode_diff_states"] == 1
    assert cf["any_mode_diff_pct"] == 50.0
    assert cf["pairwise"]["FAST vs SAFE"]["action_diff"] == 1
    assert cf["pairwise"]["FAST vs SAFE"]["tool_diff"] == 1

    # eval_offline summarize per_mode + steering
    eval_rows = [
        {"id": "s1", "mode_tag": "FAST", "tool": "buy_listed", "pred_tool": "buy_listed",
         "parse_error": None, "name_ok": True, "args_exact": True, "args_tol": True,
         "args_with_state": True, "gen_tokens": 20, "pred_key": "buy:p1", "tgt_key": "buy:p1"},
        {"id": "s1", "mode_tag": "SAFE", "tool": "wait", "pred_tool": "wait",
         "parse_error": None, "name_ok": True, "args_exact": True, "args_tol": True,
         "args_with_state": True, "gen_tokens": 10, "pred_key": "wait:", "tgt_key": "wait:"},
        {"id": "s2", "mode_tag": "FAST", "tool": "buy_listed", "pred_tool": "buy_listed",
         "parse_error": None, "name_ok": True, "args_exact": True, "args_tol": True,
         "args_with_state": True, "gen_tokens": 20, "pred_key": "buy:p2", "tgt_key": "buy:p2"},
        {"id": "s2", "mode_tag": "SAFE", "tool": "buy_listed", "pred_tool": "buy_listed",
         "parse_error": None, "name_ok": True, "args_exact": True, "args_tol": True,
         "args_with_state": True, "gen_tokens": 20, "pred_key": "buy:p2", "tgt_key": "buy:p2"},
    ]
    s = EO.summarize(eval_rows)
    assert set(s["per_mode"]) == {"FAST", "SAFE"}
    assert s["steering"]["divergent_target_pairs"] == 1
    assert s["steering"]["pred_diverge_rate"] == 1.0
    assert s["steering"]["both_exact_rate"] == 1.0


def test_eval_offline_select_examples_keeps_paired_groups():
    exs = []
    for i in range(20):
        for m in ("A", "B", "C"):
            exs.append({"id": f"st_{i}", "meta": {"mode_tag": m}})
    picked = EO.select_examples(exs, limit=15)
    assert len(picked) == 15
    by_id = {}
    for e in picked:
        by_id.setdefault(e["id"], set()).add(e["meta"]["mode_tag"])
    assert len(by_id) == 5
    assert all(v == {"A", "B", "C"} for v in by_id.values())
