"""Train/inference prompt parity: what training/data/render.py renders for an oracle seat is
byte-identical to what the engine's LLMPolicy sends when the same seat is an LLM agent.

Run A: the oracle seats are scripted policies (how training data is generated).
Run B: the same seats are LLM agents whose "model" is the oracle (training/data/oracle_llm.py:
       an adlmarket ModelClient with an in-process endpoint), with save_prompts on.
Both markets play out identically, and for every turn of every oracle seat
render(A) == the `llm.messages` logged in B, tools == the logged tools.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adlmarket.config import MarketSpec

from training.data import minirun, render
from training.data.oracle_llm import default_cost, target_cost

ORACLES = {"oracle_seller": "seller", "oracle_buyer": "buyer"}


def _turns(engine: Path) -> list[tuple]:
    rows = []
    for md in render.market_dirs([engine]):
        for line in (md / "events.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["type"] == "turn":
                rows.append((md.name, r["tick"], r["agent"], r["tool"], r["args"], r["result"]))
    return rows


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("parity")
    a = minirun.play(tmp / "A", ORACLES, as_llm=False, rotate=True)
    b = minirun.play(tmp / "B", ORACLES, as_llm=True, rotate=True)
    return a, b


def _logged(engine: Path, market: str, agent: str) -> tuple[list, dict]:
    md = engine / "markets" / market
    msgs = []
    for line in (md / "events.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] == "turn" and r["agent"] == agent and r["llm"] and "messages" in r["llm"]:
            msgs.append(r["llm"]["messages"])
    agents = {json.loads(l)["agent"]: json.loads(l) for l in (md / "agents.jsonl").read_text().splitlines()}
    return msgs, agents[agent]


def test_same_play(runs):
    a, b = runs
    ta, tb = _turns(a), _turns(b)
    assert len(ta) == len(tb) > 0
    for x, y in zip(ta, tb):
        assert x[:4] == y[:4]
        assert x[4] == y[4]          # numeric equality (12.0 == 12 after the template round trip)
        assert x[5] == y[5]


def test_render_matches_engine_prompts(runs):
    a, b = runs
    cost = target_cost(default_cost)
    n_checked = 0
    for md in render.market_dirs([a]):
        log = render.load_market(md)
        exs = render.examples_from_market(log, render.default_selection(), cost)
        for agent in ORACLES:
            mine = sorted([e for e in exs if e["agent"] == agent], key=lambda e: e["turn"])
            logged, arow = _logged(b, md.name, agent)
            assert len(mine) == len(logged) == 30
            assert mine[0]["messages"][0]["content"] == arow["system_prompt"]
            for ex, msgs in zip(mine, logged):
                assert json.dumps(ex["messages"], ensure_ascii=False) == json.dumps(msgs, ensure_ascii=False), \
                    f"{md.name} {agent} turn {ex['turn']}"
                assert ex["tools"] == arow["tools"]
                n_checked += 1
    assert n_checked == 5 * 2 * 30


def test_render_llm_seat_replays_its_own_log(runs):
    """The LLM-seat path of the renderer (replay from an LLM run) reproduces the log too."""
    _, b = runs
    spec = MarketSpec(**minirun.market_spec())
    sel = render.Selection(agents=set(ORACLES))
    for md in render.market_dirs([b])[:2]:
        log = render.load_market(md)
        exs = render.examples_from_market(log, sel, lambda t: 0, spec_override=spec)
        for agent in ORACLES:
            mine = sorted([e for e in exs if e["agent"] == agent], key=lambda e: e["turn"])
            logged, _ = _logged(b, md.name, agent)
            assert [e["messages"] for e in mine] == logged
            # the next turn's history holds this turn's target verbatim
            for cur, nxt in zip(mine, mine[1:]):
                assert cur["target"] in nxt["messages"]


def test_round_budget_exhaustion_replay(tmp_path):
    """A reply costing 2,710 tokens exhausts the 8,192-token round budget after 3 turns: the
    engine then waits for the agent without a call (and appends a stray tool message to its
    history). The renderer reproduces those prompts exactly."""
    big = lambda raw: 2710                                               # noqa: E731
    b = minirun.play(tmp_path / "B", {"oracle_seller": "seller"}, as_llm=True, cost=big)
    spec = MarketSpec(**minirun.market_spec())
    md = render.market_dirs([b])[0]
    log = render.load_market(md)
    exs = render.examples_from_market(log, render.Selection(agents={"oracle_seller"}),
                                      lambda t: 0, spec_override=spec)
    logged, _ = _logged(b, md.name, "oracle_seller")
    mine = sorted(exs, key=lambda e: e["turn"])
    assert len(logged) == 5 * 3 and [e["messages"] for e in mine] == logged
    # round 2 opens with the engine's stray tool messages of the 3 budget waits in its history
    first_r2 = next(e for e in mine if e["round"] == 2)
    assert sum(1 for m in first_r2["messages"] if m["role"] == "tool") > \
        sum(1 for m in first_r2["messages"] if m["role"] == "assistant")
