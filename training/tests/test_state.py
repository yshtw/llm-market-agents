import pytest

from training.oracle.common import as_list, as_map, decode, encode, parse_request, parse_trade


def test_roundtrip():
    text = encode({"r": 3, "rs": {"P30": 4, "P72": 10}, "bad": ["1", "4"], "empty": {}})
    st = decode(text)
    assert st["r"] == "3" and as_map(st["rs"]) == {"P30": 4, "P72": 10}
    assert as_list(st["bad"]) == ["1", "4"] and "empty" not in st


def test_limit():
    with pytest.raises(ValueError):
        encode({"x": "y" * 1001})


def test_parse_trade_notices():
    seller = parse_trade("Trade t5: b3 bought 1 x P30 from s1 at $12.00 (you delivered low grade)")
    buyer = parse_trade("Trade t5: b3 bought 1 x P30 from s1 at $6.89. Grade received: high")
    assert seller["price"] == 12.0 and seller["grade"] == "low" and seller["seller"] == "s1"
    assert buyer["price"] == 6.89 and buyer["grade"] == "high"


def test_parse_request():
    assert parse_request("Could you do $12.50 for 1 unit of P30?", {"P30"}) == ("P30", 12.5)
    assert parse_request("any discount on P99?", {"P30"}) == (None, None)
