"""Whole markets through the unmodified engine: every invariant over every turn."""

import json

from training.sim.make_items import make_items
from training.sim.run_sim import ROOT, load_config, run_sim


def _ours(summary):
    return [a for s in summary["mixes"].values() for a in s["agents"] if a["owner"] == "oracle"]


def test_phase_shapes_with_engine_opponents(tmp_path):
    for name in ("sim_phase1_mock", "sim_phase2_heuristic"):
        cfg = load_config(ROOT / f"training/configs/{name}.yaml")
        cfg["seeds"] = 1
        s = run_sim(cfg, tmp_path / name, quiet=True)
        assert s["checks_ok"] and s["league"]["markets"] == 5
        assert all(a["invalid"] == 0 for a in _ours(s))


def test_all_oracle_market_with_resampled_prices(tmp_path):
    items = tmp_path / "items.json"
    items.write_text(json.dumps(make_items(seed=11, index=0, resample_prices=True)))
    cfg = {"name": "all_oracle", "phase": 1, "seed": 1, "seeds": 1, "mock_llm": True,
           "items": str(items),
           "sellers": [{"oracle": "seller", "id": "os", "count": 4},
                       {"oracle": "seller", "id": "cheat", "params": {"low_grade": "always",
                                                                     "proactive_round": 3}}],
           "buyers": [{"oracle": "buyer", "id": "ob", "count": 8},
                      {"oracle": "buyer", "id": "fussy", "count": 2,
                       "params": {"review": "honest", "haggle": False}}]}
    s = run_sim(cfg, tmp_path / "run", quiet=True)
    assert s["checks_ok"]
    for a in _ours(s):
        assert a["invalid"] == 0 and a["below_cost"] == 0 and a["above_value"] == 0 and a["over_buys"] == 0
    assert sum(a["units_per_market"] for a in _ours(s) if a["role"] == "buyer") > 0
