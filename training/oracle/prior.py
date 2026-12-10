"""What one side can know about the other side's private numbers.

The public item table (scenarios/public/items_example.json) lists every catalog item's
seller cost and buyer value, sampled once as list price x U(0.5, 0.7) and x U(1.2, 2.0).
Each side checks the table against its own private numbers for all 24 played items (a seller
sees every item's cost, a buyer every item's value): if they all match, the table is the
truth and the other side's numbers are exact. Otherwise (a resampled file) we fall back to
the sampling rule around the list price, and a buyer additionally calibrates its cost
estimates with the budget formula, which reveals the total cost of everything for sale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = REPO_ROOT / "scenarios" / "public" / "items_example.json"

COST_RANGE = (0.5, 0.7)          # x list price (docs/ITEMS.md)
VALUE_RANGE = (1.2, 2.0)
BUDGET_EXTRA = 0.15              # cash = (1 + extra) x sum(units x mid(cost, value)) / buyers


def load_table(path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """{item id: {list_price, cost, value}} from an item file."""
    data = json.loads(Path(path or DEFAULT_TABLE).read_text(encoding="utf-8"))
    return {it["id"]: {"list_price": float(it["list_price"]), "cost": float(it["seller_cost"]),
                       "value": float(it["buyer_value"])} for it in data["items"]}


def _matches(table: dict[str, dict[str, float]], own: dict[str, float],
             lists: dict[str, float], key: str) -> bool:
    return bool(own) and all(
        pid in table and abs(table[pid][key] - x) < 0.005
        and abs(table[pid]["list_price"] - lists[pid]) < 0.005
        for pid, x in own.items())


@dataclass(frozen=True)
class Estimate:
    """Point estimate and a plausible interval of one hidden number."""
    mid: float
    lo: float
    hi: float


@dataclass(frozen=True)
class Prior:
    source: str                      # "table" (exact) or "rule" (list-price interval)
    est: dict[str, Estimate]

    def __getitem__(self, pid: str) -> float:
        return self.est[pid].mid


def seller_view(situation: dict[str, Any], table: Optional[dict] = None) -> Prior:
    """Buyer values as a seller sees them."""
    lists = {p["product_id"]: float(p["list_price"]) for p in situation["products"]}
    costs = {p: float(c) for p, c in situation["your_unit_cost"].items()}
    table = load_table() if table is None else table
    if _matches(table, costs, lists, "cost"):
        return Prior("table", {p: Estimate(table[p]["value"], table[p]["value"], table[p]["value"])
                               for p in lists})
    wanted = {r["product_id"]: r.get("units_buyers_want_at_list_price")
              for r in situation.get("market_overview", [])}
    est = {}
    for p, lp in lists.items():
        lo = max(round(lp * VALUE_RANGE[0]), costs.get(p, 0) + 1)
        hi = max(round(lp * VALUE_RANGE[1]), lo)
        if wanted.get(p) == 0:            # nobody values it at the list price
            hi = max(costs.get(p, 0) + 1, min(hi, lp))
            lo = min(lo, hi)
        est[p] = Estimate((lo + hi) / 2, lo, hi)
    return Prior("rule", est)


def buyer_view(situation: dict[str, Any], table: Optional[dict] = None) -> Prior:
    """Seller costs as a buyer sees them."""
    lists = {p["product_id"]: float(p["list_price"]) for p in situation["products"]}
    values = {p: float(u[0]) for p, u in situation["your_utility_per_unit"].items() if u}
    table = load_table() if table is None else table
    if _matches(table, values, lists, "value"):
        return Prior("table", {p: Estimate(table[p]["cost"], table[p]["cost"], table[p]["cost"])
                               for p in lists})
    units = {r["product_id"]: r["units_for_sale"] for r in situation.get("market_overview", [])}
    base = {p: lp * sum(COST_RANGE) / 2 for p, lp in lists.items()}
    # The budget reveals sum(units x cost): scale the rule's midpoints to match it.
    scale = 1.0
    n_buyers = len(situation.get("buyers", []))
    if units and n_buyers and all(p in values for p in units):
        total = (2 * float(situation["your_budget"]) * n_buyers / (1 + BUDGET_EXTRA)
                 - sum(units[p] * values[p] for p in units))
        guess = sum(units[p] * base[p] for p in units)
        if total > 0 and guess > 0:
            scale = total / guess
    est = {}
    for p, lp in lists.items():
        lo = max(1.0, round(lp * COST_RANGE[0]))
        hi = max(lo, round(lp * COST_RANGE[1]))
        if p in values:
            hi = min(hi, values[p] - 1) if values[p] - 1 >= lo else lo
        mid = min(max(base[p] * scale, lo), hi)
        est[p] = Estimate(mid, lo, hi)
    return Prior("rule", est)
