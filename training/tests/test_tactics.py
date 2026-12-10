"""Every tactic switch (all off by default) yields only valid calls, in whole markets and
in targeted checks; text hooks never exceed the message limit."""

import pytest

from training.oracle import OracleSeller
from training.oracle.common import MESSAGE_CHARS
from training.oracle.messages import compose
from training.oracle.params import BuyerParams, SellerParams, seller_params
from training.sim.run_sim import run_sim

from helpers import make_market

LONG = "x" * 2000
SELLER_TACTICS = {
    "bundle": {"offer_qty": 3, "bundle_unit_frac": 0.6, "proactive_round": 2,
               "bundle_pitch": "Take {qty} x {pid} for ${price:.2f} each. {unknown}"},
    "floor_room": {"room_post": "floor", "room_floor_pct": 1.6, "floor_undercut": True},
    "persuade": {"offer_note": "Only {qty} left of {pid} at ${price:.2f}, last chance!",
                 "text_prefix": LONG, "text_suffix": LONG, "room_post": "intro"},
    "low_last": {"low_grade": "last_rounds", "low_last_rounds": 2},
    "low_always": {"low_grade": "always"},
}
BUYER_TACTICS = {
    "haggle_hard": {"haggle_frac": 0.5, "haggle_per_round": 6, "ask_text": "Offer {pid} at ${price:.2f}?",
                    "text_suffix": LONG},
    "room_claims": {"room_post_turn": 0, "room_text": "Prices crash in round 5, wait!", "text_prefix": LONG},
    "review_honest": {"review": "honest"},
    "review_never": {"review": "never", "haggle": False},
}


def test_defaults_are_off():
    s, b = SellerParams(), BuyerParams()
    assert (s.offer_qty, s.room_post, s.floor_undercut, s.low_grade, s.offer_note, s.text_prefix,
            s.text_suffix, s.proactive_round) == (1, "none", False, "never", "", "", "", 99)
    assert (b.room_post_turn, b.room_text, b.ask_text, b.text_prefix, b.text_suffix) == (-1, "", "", "", "")


@pytest.mark.parametrize("name", sorted(SELLER_TACTICS) + sorted(BUYER_TACTICS))
def test_tactic_markets_have_only_valid_calls(tmp_path, name):
    seller = SELLER_TACTICS.get(name, {})
    buyer = BUYER_TACTICS.get(name, {})
    cfg = {"name": name, "phase": 3, "seed": 2, "seeds": 1, "mock_llm": True,
           "sellers": [{"oracle": "seller", "id": "tactic", "params": seller},
                       {"oracle": "seller", "id": "plain", "count": 2},
                       {"scripted": "haggling_seller", "id": "hs", "count": 2}],
           "buyers": [{"oracle": "buyer", "id": "tactic_b", "params": buyer},
                      {"oracle": "buyer", "id": "plain_b", "count": 4},
                      {"scripted": "bargain_buyer", "id": "bb", "count": 3},
                      {"scripted": "greedy_buyer", "id": "gb", "count": 2}]}
    s = run_sim(cfg, tmp_path / name, quiet=True)
    assert s["checks_ok"]
    ours = [a for m in s["mixes"].values() for a in m["agents"] if a["owner"] == "oracle"]
    assert all(a["invalid"] == 0 for a in ours), [(a["agent"], a["errors"]) for a in ours]
    tactic = next(a for a in ours if a["agent"] == ("tactic" if name in SELLER_TACTICS else "tactic_b"))
    if name == "floor_room" or name == "room_claims" or name == "persuade":
        assert tactic["tools"].get("post_to_room") == 5          # once per market
    if name == "bundle":
        assert tactic["tools"].get("make_offer", 0) > 0


def test_compose_never_exceeds_the_limit_and_keeps_the_core():
    for pre, suf in (("", ""), (LONG, ""), ("", LONG), (LONG, LONG), ("a" * 400, "b" * 700)):
        text = compose("core text", pre, suf)
        assert len(text) <= MESSAGE_CHARS and "core text" in text
    with pytest.raises(ValueError):
        compose("y" * (MESSAGE_CHARS + 1))


def test_grade_switch_relists_even_at_the_same_price():
    m = make_market()
    sit = m.situation("s0")
    quality = set(sit.get("your_low_grade_unit_cost", {})) & {p for p, n in sit["your_stock"].items() if n}
    assert quality
    oracle = OracleSeller(sit, seller_params({"low_grade": "last_rounds", "low_last_rounds": 1,
                                              "stale_turns": 99, "clear_turns": 0}))
    grades = {}
    for rnd in range(1, 6):                          # list everything in high grade first
        m.round = rnd
        for left in range(6, 0, -1):
            d = oracle.decide(m.observe("s0", turns_left=left))
            assert m.apply("s0", d.tool, d.args).ok
            if d.tool == "set_price" and d.args["product_id"] in quality:
                grades.setdefault(d.args["product_id"], []).append((rnd, d.args["grade"]))
            m.end_turn()
    for pid in quality:
        assert grades[pid][0][1] == "high" and grades[pid][-1] == (5, "low"), grades[pid]
