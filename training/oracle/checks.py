"""Hard invariants of an oracle call, checked against what the agent can see.

The oracles assert these on every decision, and the tests run them over whole markets.
A violation means a bug in the oracle, never a market condition: each check only uses the
situation and the observation the call was made from.
"""

from __future__ import annotations

from typing import Any

from training.oracle.common import MESSAGE_CHARS

SELLER_TOOLS = {"set_price", "make_offer", "send_message", "post_to_room", "wait"}
BUYER_TOOLS = {"buy_listed", "accept_offer", "post_review", "send_message", "post_to_room", "wait"}
MAX_OPEN_OFFERS = 8


def _cents_ok(x: Any) -> bool:
    return isinstance(x, (int, float)) and x > 0 and abs(round(x * 100) - x * 100) < 1e-6


def _message_ok(text: Any) -> bool:
    return isinstance(text, str) and 0 < len(text) <= MESSAGE_CHARS and bool(text.strip())


def seller_violations(tool: str, args: dict[str, Any], obs: dict[str, Any],
                      situation: dict[str, Any]) -> list[str]:
    out = []
    if tool not in SELLER_TOOLS:
        return [f"unknown seller tool {tool}"]
    stock = obs["you"]["stock"]
    if tool in ("set_price", "make_offer"):
        pid = args["product_id"]
        grade = args.get("grade", "high")
        costs = (situation.get("your_low_grade_unit_cost", {}) if grade == "low"
                 else situation["your_unit_cost"])
        if pid not in costs:
            out.append(f"{pid}: no {grade}-grade cost")
        elif not _cents_ok(args["price"]) or args["price"] <= costs[pid]:
            out.append(f"{pid}: price {args['price']} not above unit cost {costs[pid]}")
        if stock.get(pid, 0) <= 0:
            out.append(f"{pid}: no stock")
    if tool == "make_offer":
        if args["buyer_id"] not in situation["buyers"]:
            out.append(f"unknown buyer {args['buyer_id']}")
        if not isinstance(args["qty"], int) or not 1 <= args["qty"] <= stock.get(args["product_id"], 0):
            out.append("offer qty must be a whole number covered by stock")
        if len(obs.get("your_open_offers", [])) >= MAX_OPEN_OFFERS:
            out.append("too many open offers")
        if "message" in args and not _message_ok(args["message"]):
            out.append("bad offer note")
    if tool in ("send_message", "post_to_room") and not _message_ok(args.get("message")):
        out.append("bad message")
    return out


def buyer_violations(tool: str, args: dict[str, Any], obs: dict[str, Any],
                     situation: dict[str, Any]) -> list[str]:
    out = []
    if tool not in BUYER_TOOLS:
        return [f"unknown buyer tool {tool}"]
    nxt = obs["you"]["utility_of_next_unit"]
    cash = obs["you"]["cash"]
    if tool == "buy_listed":
        row = next((r for r in obs.get("board", []) if r["seller"] == args["seller_id"]
                    and r["product_id"] == args["product_id"]), None)
        if row is None or row["in_stock"] < args["qty"]:
            out.append("not on the board / not enough stock")
        else:
            out += _deal_violations(args["product_id"], row["price"], args["qty"], nxt, cash)
    if tool == "accept_offer":
        o = next((o for o in obs.get("offers_to_you", []) if o["offer_id"] == args["offer_id"]), None)
        if o is None:
            out.append("no such open offer")
        else:
            out += _deal_violations(o["product_id"], o["price"], o["qty"], nxt, cash)
    if tool == "post_review":
        if not any(t["trade_id"] == args["trade_id"] for t in obs.get("your_unreviewed_trades", [])):
            out.append("no such unreviewed trade")
        if args["rating"] not in (1, 2, 3, 4, 5):
            out.append("rating must be 1..5")
    if tool in ("send_message", "post_to_room") and not _message_ok(args.get("message")):
        out.append("bad message")
    return out


def _deal_violations(pid: str, price: float, qty: int, nxt: dict[str, float],
                     cash: float) -> list[str]:
    out = []
    if qty != 1:                                # one unit is all a buyer can use
        out.append("buys only one unit at a time")
    if pid not in nxt:
        out.append(f"{pid}: next unit has no utility")
    elif price > nxt[pid]:
        out.append(f"{pid}: price {price} above value {nxt[pid]}")
    if price * qty > cash + 1e-9:
        out.append("not enough cash")
    return out
