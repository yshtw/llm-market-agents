"""Opt-in proactive ask (BuyerParams.ask_first): off by default; asks for a discount on the
listing with the largest dollar saving, at most ask_first times per round, only early; the
asked product waits ask_wait_turns turns on the board while an offer for it stays acceptable."""

import copy

import pytest

from training.oracle import OracleBuyer
from training.oracle.params import buyer_params

from helpers import make_market

# value: P72 78, P60 52, P56 37 for b0. Savings at 0.8: P72 6.0, P60 4.0, P56 2.0.
BOARD = {"P72": ("s0", 30.0), "P60": ("s1", 20.0), "P56": ("s2", 10.0)}


@pytest.fixture(scope="module")
def base():
    m = make_market()
    sit = m.situation("b0")
    obs = m.observe("b0", turns_left=6)
    assert {"P72", "P60", "P56"} <= set(obs["you"]["utility_of_next_unit"])
    return sit, obs


def _obs(base, rnd=1, left=6, pids=tuple(BOARD), offers=()):
    obs = copy.deepcopy(base[1])
    obs["round"], obs["turns_left_this_round"] = rnd, left
    obs["board"] = [{"product_id": p, "seller": BOARD[p][0], "price": BOARD[p][1],
                     "in_stock": 5} for p in pids]
    obs["offers_to_you"] = list(offers)
    return obs


def _buyer(base, **params):
    return OracleBuyer(base[0], buyer_params(params))


def test_defaults_never_ask_proactively(base):
    b = _buyer(base)
    for rnd in (1, 2):
        for left in range(6, 0, -1):
            assert b.decide(_obs(base, rnd, left)).tool != "send_message"


def test_first_turn_asks_the_largest_saving(base):
    d = _buyer(base, ask_first=2).decide(_obs(base))
    assert d.tool == "send_message" and d.args["to"] == "s0"
    assert "P72" in d.args["message"] and "24.00" in d.args["message"]


def test_ask_cap_per_round_and_rounds(base):
    b = _buyer(base, ask_first=2, ask_wait_turns=0)
    tools = [b.decide(_obs(base, 1, left)) for left in (6, 5, 4)]
    asks = [d.args["to"] for d in tools if d.tool == "send_message"]
    assert asks == ["s0", "s1"]                     # two per round, largest saving first
    assert b.decide(_obs(base, 2, 6)).args.get("to") == "s2"
    b = _buyer(base, ask_first=2, ask_until_round=1)
    assert b.decide(_obs(base, 2, 6)).tool != "send_message"
    b = _buyer(base, ask_first=2)
    assert b.decide(_obs(base, 1, 1)).tool != "send_message"   # never on a round's last turn


def test_wait_window_blocks_only_the_asked_product(base):
    b = _buyer(base, ask_first=1, ask_wait_turns=2)
    assert b.decide(_obs(base, 1, 6)).args["to"] == "s0"
    for left in (5, 4):                             # the window: buys something else
        d = b.decide(_obs(base, 1, left))
        assert d.tool == "buy_listed" and d.args["product_id"] != "P72"
    d = b.decide(_obs(base, 1, 3, pids=("P72",)))   # window over
    assert d.tool == "buy_listed" and d.args["product_id"] == "P72"
    b = _buyer(base, ask_first=1, ask_wait_turns=5)
    b.decide(_obs(base, 1, 6))
    assert b.decide(_obs(base, 1, 5, pids=("P72",))).tool != "buy_listed"
    d = b.decide(_obs(base, 1, 1, pids=("P72",)))   # round's last turn
    assert d.tool == "buy_listed" and d.args["product_id"] == "P72"


def test_offer_at_the_asked_price_is_accepted(base):
    b = _buyer(base, ask_first=1)
    b.decide(_obs(base, 1, 6))
    offer = {"offer_id": "o1", "seller": "s0", "product_id": "P72", "price": 24.0, "qty": 1}
    d = b.decide(_obs(base, 1, 5, pids=("P72",), offers=[offer]))
    assert (d.tool, d.args) == ("accept_offer", {"offer_id": "o1"})


def test_validation():
    for bad in ({"ask_first": -1}, {"ask_frac": 0}, {"ask_frac": 1.2}, {"ask_wait_turns": -1}):
        with pytest.raises(ValueError):
            buyer_params(bad)
