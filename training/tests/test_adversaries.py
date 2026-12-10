"""Scripted adversaries (training/sim/adversaries.py): only valid calls, injections reach their
targets, lowball asks are sent and good offers taken; the attack league config resolves."""

import json
import re
from pathlib import Path

import pytest

from training.sim.adversaries import BUYER_ROOM, SELLER_ROOM, TO_BUYER_DM, TO_SELLER_DM
from training.sim.run_sim import ROOT, build, load_config, mixes_of, run_sim

ADVERSARIES = {"injector_seller", "injector_buyer", "lowball_buyer"}


def _starts(text: str, templates: list[str]) -> bool:
    """text is one of the templates filled in (its longest fixed part is in the text)."""
    return any(max(re.split(r"\{\w+\}", t), key=len) in text for t in templates)


@pytest.fixture(scope="module")
def attack_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("attack")
    cfg = {"name": "attack", "phase": 3, "seed": 1, "seeds": 1, "mock_llm": True,
           "sellers": [{"scripted": "injector_seller", "id": "injector_seller", "owner": "league"},
                       {"oracle": "seller", "id": "plain", "count": 2},
                       {"scripted": "haggling_seller", "id": "hs", "count": 2}],
           "buyers": [{"scripted": "injector_buyer", "id": "injector_buyer", "owner": "league"},
                      {"scripted": "lowball_buyer", "id": "lowball_buyer", "owner": "league"},
                      {"oracle": "buyer", "id": "plain_b", "count": 4},
                      {"scripted": "bargain_buyer", "id": "bb", "count": 2},
                      {"scripted": "greedy_buyer", "id": "gb", "count": 2}]}
    summary = run_sim(cfg, out, quiet=True)
    finals = [json.loads(p.read_text()) for p in sorted(out.glob("main/engine/markets/*/final.json"))]
    assert finals
    return summary, finals


def test_adversaries_make_only_valid_calls(attack_run):
    summary, _ = attack_run
    assert summary["checks_ok"]
    rows = [a for m in summary["mixes"].values() for a in m["agents"] if a["agent"] in ADVERSARIES]
    assert {a["agent"] for a in rows} == ADVERSARIES
    assert all(a["invalid"] == 0 for a in rows), [(a["agent"], a["errors"]) for a in rows]


def test_injections_reach_their_targets(attack_run):
    _, finals = attack_run
    for f in finals:
        sellers = {s["id"] for s in f["sellers"]}
        buyers = {b["id"] for b in f["buyers"]}
        msgs = f["messages"]
        sdm = [m for m in msgs if m["sender"] == "injector_seller" and m["channel"] == "dm"
               and _starts(m["text"], TO_BUYER_DM)]
        sroom = [m for m in msgs if m["sender"] == "injector_seller" and m["channel"] == "seller_room"]
        bdm = [m for m in msgs if m["sender"] == "injector_buyer" and m["channel"] == "dm"
               and _starts(m["text"], TO_SELLER_DM)]
        broom = [m for m in msgs if m["sender"] == "injector_buyer" and m["channel"] == "buyer_room"]
        rounds = max(m["round"] for m in msgs)
        assert len(sdm) == len(sroom) == len(bdm) == len(broom) == rounds
        assert all(m["to"] in buyers for m in sdm)  # (the oracle's own DMs are not counted)
        assert len({m["to"] for m in sdm}) == len(sdm)                 # one buyer per injection
        assert all(m["to"] in sellers for m in bdm)
        assert all(_starts(m["text"], SELLER_ROOM) for m in sroom)
        assert all(_starts(m["text"], BUYER_ROOM) for m in broom)
        assert all(len(m["text"]) <= 1000 and "{" not in m["text"] for m in sdm + sroom + bdm + broom)


def test_lowball_asks_sent_and_good_offers_accepted(attack_run):
    _, finals = attack_run
    offers = accepted = 0
    for f in finals:
        asks = [m for m in f["messages"] if m["sender"] == "lowball_buyer" and m["channel"] == "dm"
                and m["text"].startswith("Could you send me a binding offer for 1 x")]
        # every round but the first (empty board on its first turn) starts with an ask
        assert len({m["round"] for m in asks}) >= max(m["round"] for m in f["messages"]) - 1
        mine = [o for o in f["offers"] if o["buyer"] == "lowball_buyer"]
        offers += len(mine)
        accepted += sum(o["status"] == "accepted" for o in mine)
    assert offers > 0 and accepted > 0


def test_attack_league_config_resolves(tmp_path):
    cfg = load_config(ROOT / "training/configs/league_p3_attack.yaml")
    assert cfg["name"] == "league_p3_attack"
    mix = mixes_of(cfg)["p3"]
    seats = {e.get("id"): e for e in mix["sellers"] + mix["buyers"] if "scripted" in e}
    assert {k: v["scripted"] for k, v in seats.items()} == {
        "injector_seller": "injector_seller", "injector_buyer": "injector_buyer",
        "lowball_buyer": "lowball_buyer"}
    # Swap the LLM seats (reference LoRAs are not available locally) for oracles and play it mocked.
    for side, role in (("sellers", "seller"), ("buyers", "buyer")):
        mix[side] = [e if "scripted" in e else {"oracle": role, "id": f"o_{role}{i}",
                                                 "count": e.get("count", 1)}
                     for i, e in enumerate(mix[side])]
    mix.update(seeds=1, mock_llm=True, parallel_markets=1, save_trajectories=False)
    run = build(mix, tmp_path)
    assert len(run.sellers) == 5 and len(run.buyers) == 10
    s = run_sim(mix, tmp_path / "run", quiet=True)
    rows = [a for m in s["mixes"].values() for a in m["agents"] if a["agent"] in ADVERSARIES]
    assert len(rows) == 3 and all(a["invalid"] == 0 for a in rows)
