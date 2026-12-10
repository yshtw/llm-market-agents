"""The oracles' hard invariants under adversarial but legal market states."""

from training.oracle import OracleBuyer, OracleSeller
from training.oracle.params import buyer_params, seller_params

from helpers import make_market


def _seller_calls(m, oracle, sid, turns):
    calls = []
    for left in turns:
        obs = m.observe(sid, turns_left=left)
        d = oracle.decide(obs)
        calls.append((d.tool, d.args))
        res = m.apply(sid, d.tool, d.args)
        assert res.ok or res.error == "no_stock", res
        m.end_turn()
        m.tick += 1
    return calls


def test_seller_never_below_cost_even_against_penny_rivals_and_lowball_asks():
    m = make_market()
    sit = m.situation("s0")
    cost = sit["your_unit_cost"]
    for p in cost:                                  # a rival lists everything at one cent
        m.apply("s1", "set_price", {"product_id": p, "price": 0.01})
        m.apply("b0", "send_message", {"to": "s0", "message": f"Could you do $0.01 for 1 x {p}?"})
    m.end_turn()
    oracle = OracleSeller(sit, seller_params({"undercut_kinds": ["competitive", "balanced", "scarce",
                                                                 "oligopoly", "monopoly"],
                                              "low_grade": "always", "proactive_round": 1}))
    calls = []
    for r in (1, 4, 5):
        m.round = r
        calls += _seller_calls(m, oracle, "s0", range(6, 0, -1))
    low = sit.get("your_low_grade_unit_cost", {})
    priced = [(t, a) for t, a in calls if t in ("set_price", "make_offer")]
    assert priced
    for tool, a in priced:
        c = low[a["product_id"]] if a.get("grade") == "low" else cost[a["product_id"]]
        assert a["price"] > c, (tool, a)
        assert tool != "make_offer" or a["qty"] == 1
    assert len(oracle.private_state) <= 1000


def test_seller_waits_in_the_last_turn():
    m = make_market()
    m.round = 5
    oracle = OracleSeller(m.situation("s0"), seller_params({}))
    assert oracle.decide(m.observe("s0", turns_left=1)).tool == "wait"


def test_buyer_never_overpays_overbuys_or_overspends():
    m = make_market()
    sit = m.situation("b0")
    value = {p: u[0] for p, u in sit["your_utility_per_unit"].items()}
    for i, p in enumerate(sorted(value)):            # prices around the value, some above it
        price = round(value[p] * (0.9 + 0.05 * (i % 5)), 2)
        m.apply(f"s{i % 5}", "set_price", {"product_id": p, "price": price})
        m.apply(f"s{(i + 1) % 5}", "make_offer", {"buyer_id": "b0", "product_id": p,
                                                  "price": round(value[p] * 0.5, 2), "qty": 2}) \
            if m.sellers[f"s{(i + 1) % 5}"].stock[p] >= 2 else None
    m.end_turn()
    m.buyers["b0"].cash = 2000                      # little cash: 20 dollars
    oracle = OracleBuyer(sit, buyer_params({"patience": {k: [1.0, 1.0] for k in
                                                         ("monopoly", "oligopoly", "scarce",
                                                          "balanced", "competitive")}}))
    for r in (1, 5):
        m.round = r
        for left in range(6, 0, -1):
            obs = m.observe("b0", turns_left=left)
            d = oracle.decide(obs)
            if d.tool == "accept_offer":
                raise AssertionError("accepted a qty-2 offer")
            if d.tool == "buy_listed":
                row = next(x for x in obs["board"] if x["seller"] == d.args["seller_id"]
                           and x["product_id"] == d.args["product_id"])
                assert row["price"] <= obs["you"]["utility_of_next_unit"][row["product_id"]]
                assert row["price"] <= obs["you"]["cash"]
            res = m.apply("b0", d.tool, d.args)
            assert res.ok, res
            m.end_turn()
    b = m.buyers["b0"]
    assert b.cash >= 0 and all(len(g) <= 1 for g in b.held.values())
