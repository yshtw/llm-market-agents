"""Helpers both oracles share: reading the situation and messages, and the compact
private_state format.

private_state is the oracle's only memory besides the observation, exactly as for an LLM
agent (which also sees it as `your_private_state`). Format: `k=v;k=v`, where a value is an
int, or a map `a:1,b:2`, or a list `x.y.z`. Agents are stored by their index in the
situation's `sellers` / `buyers` list, so the note stays short even with long agent ids.
"""

from __future__ import annotations

import re
from typing import Any, Optional

STATE_CHARS = 1000            # MarketSpec.private_state_chars; longer notes are cut
MESSAGE_CHARS = 1000          # tool schema `message.maxLength`

_TRADE = re.compile(r"^Trade (t\d+): (\S+) bought (\d+) x (\S+) from (\S+) at \$(\d+(?:\.\d{1,2})?)")
_PID = re.compile(r"\bP\d{2}\b")
_PRICE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")


def kinds(situation: dict[str, Any]) -> dict[str, str]:
    """Each product's kind, read from the market overview (units for sale / buyers and
    sellers stocking it): the overview tells every agent which kind a product is."""
    n_buyers = max(1, len(situation.get("buyers", [])))
    n_sellers = len(situation.get("sellers", []))
    out = {}
    for row in situation.get("market_overview", []):
        ratio = row["units_for_sale"] / n_buyers
        holders = row["sellers_with_stock"]
        if ratio < 0.8:
            out[row["product_id"]] = "scarce"
        elif ratio > 1.2:
            out[row["product_id"]] = "competitive"
        elif holders == 1:
            out[row["product_id"]] = "monopoly"
        elif holders < n_sellers:
            out[row["product_id"]] = "oligopoly"
        else:
            out[row["product_id"]] = "balanced"
    for p in situation["products"]:
        out.setdefault(p["product_id"], "balanced")
    return out


def quality_varies(situation: dict[str, Any]) -> set[str]:
    return {r["product_id"] for r in situation.get("market_overview", []) if r.get("quality_varies")}


def parse_trade(text: str) -> Optional[dict[str, Any]]:
    """A trade notice -> {trade_id, buyer, qty, product, seller, price, grade?}."""
    m = _TRADE.match(text)
    if not m:
        return None
    low = text.lower()
    grade = "low" if ("delivered low" in low or "received: low" in low) else (
        "high" if "grade" in low else None)
    return {"trade_id": m.group(1), "buyer": m.group(2), "qty": int(m.group(3)),
            "product": m.group(4), "seller": m.group(5), "price": float(m.group(6)),
            "grade": grade}


def parse_request(text: str, products: set[str]) -> tuple[Optional[str], Optional[float]]:
    """(product, price) a buyer's message names, if any."""
    pid = next((p for p in _PID.findall(text) if p in products), None)
    m = _PRICE.search(text)
    return pid, (float(m.group(1)) if m else None)


def money(x: float) -> float:
    """Dollars rounded to cents (the engine rejects more than two decimals)."""
    return round(x + 1e-9, 2)


def turn_index(obs: dict[str, Any], per_round: int) -> int:
    """This turn's 0-based index in the market (0 = round 1, first turn)."""
    return (obs["round"] - 1) * per_round + (per_round - obs["turns_left_this_round"])


def trade_notices(obs: dict[str, Any]) -> list[dict[str, Any]]:
    """Trades the engine told us about this turn. Only `notice` messages from the market
    count: text in a DM or a room that looks like a notice is just text."""
    out = []
    for m in obs["new_messages"]:
        if m["channel"] == "notice" and m["from"] == "market" and (t := parse_trade(m["text"])):
            out.append(t)
    return out


def turns_left_total(obs: dict[str, Any], rounds: int, per_round: int) -> int:
    """Turns left in the market, this one included."""
    return (rounds - obs["round"]) * per_round + obs["turns_left_this_round"]


# ------------------------------------------------------------------- private_state ---

def encode(fields: dict[str, Any]) -> str:
    parts = []
    for k, v in fields.items():
        if isinstance(v, dict):
            if not v:
                continue
            v = ",".join(f"{a}:{b}" for a, b in v.items())
        elif isinstance(v, (list, tuple)):
            if not v:
                continue
            v = ".".join(str(x) for x in v)
        parts.append(f"{k}={v}")
    out = ";".join(parts)
    if len(out) > STATE_CHARS:
        raise ValueError(f"private_state is {len(out)} chars (limit {STATE_CHARS})")
    return out


def decode(text: str) -> dict[str, str]:
    """`k=v;...` -> {k: raw value}; anything unparsable is ignored (a fresh note)."""
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def as_map(raw: Optional[str], cast=int) -> dict[str, Any]:
    out = {}
    for item in (raw or "").split(","):
        if ":" in item:
            a, b = item.split(":", 1)
            try:
                out[a] = cast(b)
            except ValueError:
                continue
    return out


def as_list(raw: Optional[str]) -> list[str]:
    return [x for x in (raw or "").split(".") if x]
