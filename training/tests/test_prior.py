import json

from training.oracle.prior import buyer_view, load_table, seller_view
from training.sim.make_items import make_items

from helpers import make_market


def test_public_table_is_recognized_by_both_sides():
    m = make_market()
    table = load_table()
    s = seller_view(m.situation("s0"))
    b = buyer_view(m.situation("b0"))
    assert s.source == "table" and b.source == "table"
    for plan in m.schema.plans:
        assert s[plan.product_id] == plan.utility[0] / 100
        assert b[plan.product_id] == plan.cost / 100
        assert table[plan.product_id]["value"] == plan.utility[0] / 100


def test_resampled_prices_fall_back_to_the_rule(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps(make_items(seed=3, index=0, resample_prices=True)))
    m = make_market(str(path))
    s = seller_view(m.situation("s0"))
    b = buyer_view(m.situation("b0"))
    assert s.source == "rule" and b.source == "rule"
    for plan in m.schema.plans:
        pid, cost, value = plan.product_id, plan.cost / 100, plan.utility[0] / 100
        assert s.est[pid].lo <= value + 1 and value - 1 <= s.est[pid].hi
        assert b.est[pid].lo <= cost <= b.est[pid].hi + 1
    # the budget leak makes the buyer's total cost estimate nearly exact
    units = {r["product_id"]: r["units_for_sale"] for r in m.overview()}
    true_total = sum(units[p.product_id] * p.cost for p in m.schema.plans) / 100
    est_total = sum(units[p] * b[p] for p in units)
    assert abs(est_total - true_total) / true_total < 0.05
