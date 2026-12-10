"""training/data/dagger.py: the relabel hook leaves render's replay untouched, keeps the
student's context, and an oracle relabelling its own seat agrees with itself.

    python3 -m pytest training/tests/test_dagger.py -q
Uses a local eval job (results/gpubox/0044_*) when present, else skips.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data import dagger as D  # noqa: E402
from training.data import render as R  # noqa: E402

JOBS = sorted((ROOT / "results/gpubox").glob("0044_*"))


def _seat(aid: str):
    if not JOBS:
        pytest.skip("no local job 0044")
    from training.oracle import register
    register()
    seats = [s for s in D.seat_markets([JOBS[0]], {aid}) if s[0].market.endswith("_r0")]
    if not seats:
        pytest.skip(f"no {aid} seat in {JOBS[0]}")
    return seats[0]


def _ctx(log, aid, spec):
    from training.data.persona import persona_text
    return R.seat_context(log, aid, persona_override=persona_text(log.agents[aid]["role"], None),
                          spec_override=spec)


def test_simulate_seat_without_relabel_unchanged():
    log, aid, spec = _seat("_v0_seller_p1")
    ctx, cost = _ctx(log, aid, spec), R.constant_cost(100)
    plain = R.simulate_seat(log, aid, ctx, cost)
    explicit = R.simulate_seat(log, aid, ctx, cost, None, relabel=None)
    assert plain == explicit and plain
    assert all("label" not in r and "logged_target" not in r for r in plain)


def test_relabel_keeps_student_context():
    log, aid, spec = _seat("_v0_seller_p1")
    cost = R.constant_cost(100)
    plain = R.simulate_seat(log, aid, _ctx(log, aid, spec), cost)
    exs, info = D.relabel_seat(log, aid, spec, None, cost)
    assert info["spec_ok"]
    assert [e["messages"] for e in exs] == [r["messages"] for r in plain]
    assert all(e["meta"]["source"] == "dagger" and e["target"] for e in exs)
    # the history carries the student's own calls, not the oracle's
    assert [e["meta"]["student_tool"] for e in exs] == [r["tool"] for r in plain]


def test_oracle_seat_agrees_with_itself():
    log, aid, spec = _seat("oracle_seller")
    exs, _ = D.relabel_seat(log, aid, spec, None, R.constant_cost(100), "student")
    agree = sum(e["meta"]["agree"] for e in exs) / len(exs)
    assert agree >= 0.98, agree
    assert not any(e["meta"]["fallback"] for e in exs)
