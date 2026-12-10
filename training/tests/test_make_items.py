from collections import Counter

from training.sim.make_items import KIND_COUNTS, make_items


def test_shape_and_rule():
    d = make_items(seed=5, index=2, resample_prices=True)
    played = [it for it in d["items"] if it.get("kind")]
    assert Counter(it["kind"] for it in played) == Counter(KIND_COUNTS)
    assert sum(1 for it in played if it.get("low_grade")) == 6
    for it in d["items"]:
        lp = it["list_price"]
        assert 1 <= it["seller_cost"] <= max(1, round(lp * 0.7))
        assert it["buyer_value"] >= it["seller_cost"] + 1
        assert it["buyer_value"] <= max(it["seller_cost"] + 1, round(lp * 2.0))
    assert make_items(5, 2, True) == d and make_items(5, 3, True) != d
