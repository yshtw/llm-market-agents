"""Tests for persona mode tags, unified group-level split joiner, and paired comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.analysis import paired_compare as PC  # noqa: E402
from training.data import join_splits as JS  # noqa: E402
from training.data import persona as P  # noqa: E402


def _fake_ex(group: str, market: str, mode: str, turn: int, price: float = 10.0) -> dict:
    sys_txt = P.persona_text("buyer", {"expect_frac": 1.0}, mode_tag=mode)
    return {
        "id": f"{group}/{market}/b1/{turn}/{mode}",
        "role": "buyer",
        "market": market,
        "agent": "b1",
        "turn": turn,
        "tick": turn,
        "round": 1,
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": f"obs {market} turn {turn}"},
        ],
        "tools": [],
        "target": {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": f"call_{turn}",
                "type": "function",
                "function": {"name": "buy_listed", "arguments": json.dumps({"price": price, "mode": mode})},
            }],
        },
        "meta": {
            "group": group,
            "persona_id": P.persona_id(sys_txt),
            "mode_tag": mode,
            "source": "dagger",
            "tool": "buy_listed",
            "weight": 1.0,
        },
    }


def test_persona_mode_tag_backward_compatible():
    plain = P.persona_text("buyer", {"expect_frac": 1.0})
    explicit_none = P.persona_text("buyer", {"expect_frac": 1.0}, mode_tag=None)
    explicit_empty = P.persona_text("buyer", {"expect_frac": 1.0}, mode_tag="   ")
    assert plain == explicit_none == explicit_empty
    assert not plain.startswith("STRATEGY MODE:")

    tagged = P.persona_text("buyer", {"expect_frac": 1.0}, mode_tag="FAST_GREEDY")
    lines = tagged.splitlines()
    assert lines[0] == "STRATEGY MODE: FAST_GREEDY"
    assert "\n".join(lines[1:]) == plain


def test_join_splits_zero_group_leakage_across_paired_modes(tmp_path: Path):
    # 10 distinct market groups, each relabelled under 3 different persona modes in separate part dirs
    modes = ["FAST_GREEDY", "CROWD_AWARE", "QUALITY_SAFE"]
    part_dirs = []
    for m_i, mode in enumerate(modes):
        pdir = tmp_path / f"part_{mode}"
        pdir.mkdir()
        rows = []
        for g in range(10):
            for rot in range(2):
                rows.append(_fake_ex(f"runA/e{g}_m0", f"e{g}_m0_r{rot}", mode, turn=1, price=10.0 + m_i))
        # Also duplicate the first row into a second file to check deduplication
        (pdir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        part_dirs.append(pdir)

    # Extra duplicate file
    dup = tmp_path / "dup.jsonl"
    dup.write_text((part_dirs[0] / "train.jsonl").read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")

    out = tmp_path / "joined"
    st = JS.join_datasets([*part_dirs, dup], out, val_frac=0.2, seed=42, dedupe=True)
    assert st["dropped"]["duplicate"] == 1
    assert st["train"]["examples"] + st["val"]["examples"] == 60

    train = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val = [json.loads(line) for line in (out / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    train_groups = {e["meta"]["group"] for e in train}
    val_groups = {e["meta"]["group"] for e in val}
    assert len(val_groups) == 2
    assert len(train_groups) == 8
    assert train_groups.isdisjoint(val_groups)
    # All 3 modes must appear in both train and val
    assert set(st["train"]["by_mode"]) == set(modes)
    assert set(st["val"]["by_mode"]) == set(modes)
    assert st["val"]["examples"] == 2 * 2 * 3  # 2 groups x 2 rotations x 3 modes


def test_paired_compare_on_local_job_0044():
    jobs = sorted((ROOT / "results/gpubox").glob("0044_*"))
    if not jobs:
        return
    res = PC.analyze(jobs, role="seller", ref="oracle_seller")
    assert res["markets"] == 10
    by_ag = {r["agent"]: r for r in res["rows"]}
    assert "oracle_seller" in by_ag and "_v0_seller_p1" in by_ag
    assert by_ag["oracle_seller"]["paired_diff"] == 0.0
    md = PC.to_markdown(res)
    assert "Paired comparison (seller, 10 markets" in md
