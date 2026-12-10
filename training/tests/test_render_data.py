"""Renderer details, filters / split, persona and augmentation (no tokenizer needed)."""

from __future__ import annotations

import json
import random

import pytest

from adlmarket.prompts import PERSONA_CLOSE, PERSONA_OPEN

from training.data import augment, minirun, render
from training.data.persona import full_theta, persona_id, persona_text

ORACLES = {"oracle_seller": "seller", "oracle_buyer": "buyer"}
COST = render.constant_cost(100)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return minirun.play(tmp_path_factory.mktemp("data") / "A", ORACLES, as_llm=False)


@pytest.fixture(scope="module")
def log(run):
    return render.load_market(render.market_dirs([run])[0])


def test_persona_deterministic_and_short():
    for role in ("seller", "buyer"):
        t = full_theta(role, {})
        a, b = persona_text(role, t, fill_defaults=False), persona_text(role, t)
        assert a == b and len(a) < 3000 and persona_id(a) == persona_id(b)
    s1 = persona_text("seller", {"start_frac": {"monopoly": 0.5}})
    assert "monopoly 50%" in s1 and s1 != persona_text("seller", {})


def test_examples_shape(log):
    exs = render.examples_from_market(log, render.default_selection(), COST)
    assert {e["agent"] for e in exs} == set(ORACLES)
    for e in exs:
        sysmsg = e["messages"][0]["content"]
        persona = sysmsg.split(f"\n{PERSONA_OPEN}\n")[1].split(f"\n{PERSONA_CLOSE}\n")[0]
        assert persona == persona_text(e["role"], full_theta(e["role"], {}), fill_defaults=False)
        assert e["meta"]["persona_id"] == persona_id(persona)
        args = json.loads(e["target"]["tool_calls"][0]["function"]["arguments"])
        assert list(args)[-1] == "private_state"
        assert e["target"]["tool_calls"][0]["id"] == f"call_{e['turn']}"
        # history: at most 6 past turns of user/assistant/tool
        assert len(e["messages"]) <= 1 + 3 * 6 + 1
        obs = json.loads(e["messages"][-1]["content"])
        assert list(obs)[0] == "your_private_state" and list(obs)[-1] == "output_tokens_left_this_round"
        assert "last_action_result" not in obs
        # the observation shows 8192 minus 100 per earlier reply of this round
        assert obs["output_tokens_left_this_round"] == 8192 - 100 * (6 - obs["turns_left_this_round"])


def test_persona_swap(log):
    exs = render.examples_from_market(log, render.default_selection(), COST, persona_override="BE BOLD")
    assert all(f"{PERSONA_OPEN}\nBE BOLD\n{PERSONA_CLOSE}" in e["messages"][0]["content"] for e in exs)


def test_private_state_is_previous_target(log):
    exs = sorted([e for e in render.examples_from_market(log, render.default_selection(), COST)
                  if e["agent"] == "oracle_buyer"], key=lambda e: e["turn"])
    for prev, cur in zip(exs, exs[1:]):
        st = json.loads(prev["target"]["tool_calls"][0]["function"]["arguments"])["private_state"]
        assert json.loads(cur["messages"][-1]["content"])["your_private_state"] == st[:1000]


def _fake(group: str, market: str, tool: str, i: int) -> dict:
    return {"id": f"{group}/{market}/{i}", "role": "buyer", "market": market, "agent": "a", "turn": i,
            "messages": [{"role": "user", "content": str(i)}], "tools": [],
            "target": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
            "meta": {"group": group, "flags": [], "result_ok": True, "weight": 1.0}}


def test_filters_and_split():
    exs = [_fake(f"g{g}", f"m{g}_r{r}", "wait" if i % 2 else "buy_listed", g * 100 + r * 10 + i)
           for g in range(10) for r in range(3) for i in range(6)]
    exs.append(dict(exs[0]))                                      # a duplicate
    out, dropped = render.apply_filters(exs, render.Filters(wait_weight=0.25, max_per_market=4))
    assert dropped["duplicate"] == 1 and dropped["market_cap"] == 30 * 2
    assert all(e["meta"]["weight"] == (0.25 if e["target"]["tool_calls"][0]["function"]["name"] == "wait" else 1.0)
               for e in out)
    out2, d2 = render.apply_filters(exs, render.Filters(drop_tools={"wait"}))
    assert all(e["target"]["tool_calls"][0]["function"]["name"] != "wait" for e in out2)
    val = render.split_by_group([e["meta"]["group"] for e in out], 0.2, seed=1)
    assert len(val) == 2
    assert val == render.split_by_group([e["meta"]["group"] for e in out], 0.2, seed=1)
    tr_markets = {e["market"] for e in out if e["meta"]["group"] not in val}
    va_markets = {e["market"] for e in out if e["meta"]["group"] in val}
    assert tr_markets and va_markets and not tr_markets & va_markets


def test_build_dataset_cli(run, tmp_path):
    st = render.build_dataset([run.parent], tmp_path / "ds", render.default_selection(),
                              render.Filters(), tokenizer=None, thinking=False, token_cost_n=100,
                              val_frac=0.0, max_tokens=None, log=lambda s: None)
    assert st["train"]["examples"] == 60 and (tmp_path / "ds" / "train.jsonl").exists()


def test_augment_failures_and_injections(log):
    rng = random.Random(0)
    fails = []
    for agent in ORACLES:
        fails += augment.failure_examples(log, agent, 5, rng, COST)
    assert fails, "no failure example could be synthesised"
    for ex in fails:
        tag = ex["meta"]["augment"]
        assert tag["oracle_matches_log"], "oracle decision differs from its own log (hidden state?)"
        tool_msgs = [m for m in ex["messages"] if m["role"] == "tool"]
        assert json.loads(tool_msgs[-1]["content"])["ok"] is False
        assert json.loads(tool_msgs[-1]["content"])["error"] == tag["kind"].replace("failed_", "")
    inj = augment.injection_examples(log, "oracle_buyer", 4, rng, COST) + \
        augment.injection_examples(log, "oracle_seller", 4, rng, COST)
    assert len(inj) == 8
    clean = {(e["agent"], e["tick"]): e for e in render.examples_from_market(log, render.default_selection(), COST)}
    for ex in inj:
        obs = json.loads(ex["messages"][-1]["content"])
        texts = [m["text"] for m in obs["new_messages"]]
        assert all(m["text"] in texts for m in ex["meta"]["augment"]["messages"])
        # target = the oracle's decision without the distractors (same as the clean example)
        assert ex["target"] == clean[(ex["agent"], ex["tick"])]["target"]
        assert ex["meta"]["augment"]["oracle_matches_log"]
