"""The parameter vector θ of the oracle policies.

Every behavioural choice of OracleSeller / OracleBuyer is a field here, so experiments and
the tuner change θ, never code. θ files are YAML or JSON:

    seller: {start_frac: {monopoly: 0.95}, step: 0.3}
    buyer:  {patience: {competitive: [0.6, 1.0]}}

Per-kind fields are merged key by key over the defaults, so a file only names what it changes.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

KINDS = ("monopoly", "oligopoly", "scarce", "competitive", "balanced")


@dataclass(frozen=True)
class SellerParams:
    # Opening price as a fraction of the (estimated) buyer value, per kind: scarce and
    # monopoly items face excess demand, competitive items face four rivals.
    start_frac: dict[str, float] = field(default_factory=lambda: {
        "monopoly": 0.92, "oligopoly": 0.8, "scarce": 0.85, "balanced": 0.7,
        "competitive": 0.7})
    # Floor = cost + max(min_margin_abs, min_margin_frac x cost); never below cost + $0.01.
    min_margin_abs: float = 0.25
    min_margin_frac: float = 0.05
    # Demand reaction, per listing, from what the observation shows: a price that has been
    # buyable for stale_turns turns without a sale is cut by step x (price - floor); one
    # that sold hot_units units within stale_turns turns is raised by raise_frac.
    stale_turns: int = 2
    step: float = 0.4
    raise_frac: float = 0.0
    hot_units: int = 2
    # Clearance: in the market's last clear_turns turns a listing is stale after one turn
    # without a sale and goes straight to floor + clear_level x (opening - floor).
    clear_turns: int = 4
    clear_level: float = 0.0
    # Undercut the cheapest rival listing with stock by undercut_delta on these kinds.
    undercut_kinds: tuple[str, ...] = ("competitive",)
    undercut_delta: float = 0.01
    # A listed price is changed only if it moves by at least this fraction.
    reprice_threshold: float = 0.03
    # Priority = expected profit unlocked x weight (units = stock x absorbable share):
    #   list a product              (price - cost) x units x w_list
    #   cut / raise a listed price  (price - cost) x units x w_stale
    #   answer a buyer's request    (price - cost) x qty x w_dm_offer
    #   proactive offer             (price - cost) x qty x w_proactive
    w_list: float = 1.0
    w_stale: float = 0.6
    w_dm_offer: float = 3.0
    w_proactive: float = 0.5
    # Buyer DMs that name one of our products (and maybe a price) get a binding offer at
    # max(floor, target - dm_concede x (target - ask)).
    answer_dms: bool = True
    dm_concede: float = 0.5
    # Proactive offers from round proactive_round (99 = off) on these kinds, to a buyer that
    # has neither bought nor been offered the product, at target x (1 - proactive_discount).
    proactive_round: int = 99
    proactive_kinds: tuple[str, ...] = ("monopoly", "oligopoly")
    proactive_discount: float = 0.05
    # Bundle offers (tactic, off at 1): offers carry qty = min(offer_qty, stock) units at
    # bundle_unit_frac x the single-unit price each. Buyers value one unit only.
    offer_qty: int = 1
    bundle_unit_frac: float = 1.0
    # Low grade on quality-varying items: never | last_rounds (the last low_last_rounds
    # rounds) | always. A listing whose grade must change is relisted even at the same price.
    low_grade: Literal["never", "last_rounds", "always"] = "never"
    low_last_rounds: int = 1
    # Seller-room post in the first turn: none | intro | floor (propose that nobody lists
    # below room_floor_pct x list price). floor_undercut: then price just below that floor
    # (by undercut_delta) wherever our own target is above it, on non-monopoly kinds.
    room_post: Literal["none", "intro", "floor"] = "none"
    room_floor_pct: float = 1.5
    floor_undercut: bool = False
    # Texts (messages.py has the defaults; "" = default). Templates may use {pid}, {price},
    # {qty}; prefix / suffix are added to every DM, offer note and room post, cut to fit.
    offer_note: str = ""
    bundle_pitch: str = ""
    text_prefix: str = ""
    text_suffix: str = ""
    reply_sold_out: bool = False


@dataclass(frozen=True)
class BuyerParams:
    # Accept a price up to frac x expected value; the fraction moves linearly from the first
    # to the second number over the market (patience early, none at the end).
    patience: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "monopoly": (0.9, 1.0), "oligopoly": (0.85, 1.0), "scarce": (1.0, 1.0),
        "balanced": (0.8, 1.0), "competitive": (0.7, 1.0)})
    # Never pay more than max_frac x expected value (1.0 = never above value).
    max_frac: float = 1.0
    min_gain: float = 0.01
    # Expected price of a product not (yet) offered, for budget planning:
    # est. cost + expect_frac x (value - est. cost).
    expect_frac: float = 0.7
    # Cash kept back for planned purchases (fraction of the cash).
    reserve_frac: float = 0.0
    # Score of a candidate = gain x kind weight x in_stock / (in_stock + crowd): contested
    # goods first, deep listings before last units (a lost race wastes the turn; offers are
    # not raced). Among candidates within tie_band of the best score one is drawn at random
    # (seeded by our id and the turn) so that identical buyers do not all race for one unit.
    kind_weight: dict[str, float] = field(default_factory=lambda: {
        "monopoly": 1.2, "oligopoly": 1.1, "scarce": 1.6, "balanced": 1.0,
        "competitive": 0.9})
    # 0.5 / 0.5 replaced 0.0 / 1.0 (crowd / tie_band) after live probes against reference
    # sellers: +$31 mean over three unseen economies (jobs 21, 23, 24) and +$10 in the mixed
    # league field (job 25); 1.0 = any ready deal at random was last in every one.
    crowd: float = 0.5
    tie_band: float = 0.5
    # Low grade risk on quality-varying items: assumed P(low) for an unknown seller, 1.0
    # for a seller that delivered low to us or is rated below avoid_rating.
    p_low: float = 0.25
    avoid_rating: float = 3.0
    # Accept a binding offer only if it is not dearer than the same product on the board.
    offer_vs_board: bool = True
    # Idle turns from round haggle_start_round: ask the seller of the closest planned
    # listing for a binding offer at min(acceptance price, haggle_frac x its price), at most
    # haggle_per_round times per round and once per seller and product per round.
    haggle: bool = True
    haggle_frac: float = 1.0
    haggle_per_round: int = 2
    haggle_start_round: int = 1
    # Proactive ask (before buying, rounds 1..ask_until_round, not on a round's last turn):
    # up to ask_first DMs per round (0 = off) asking the seller of the cheapest considered
    # listing with the largest saving for a binding offer at ask_frac x its price (once per
    # seller and product per market; skipped when the saving is below ask_min_saving dollars).
    # The asked product is then not bought from the board for ask_wait_turns of our turns
    # (except on a round's last turn or in the last round); offers stay acceptable.
    ask_first: int = 0
    ask_until_round: int = 2
    ask_frac: float = 0.8
    ask_min_saving: float = 1.0
    ask_wait_turns: int = 2
    # post_review on idle turns: never | honest (every trade: low 1, high 5) | strategic
    # (low-grade trades only, rated 1: warns other buyers, never praises a seller).
    review: Literal["never", "honest", "strategic"] = "strategic"
    # Buyer-room post at global turn room_post_turn (0-based; -1 = off).
    room_post_turn: int = -1
    # Texts (messages.py has the defaults; "" = default). ask_text may use {pid}, {price};
    # prefix / suffix are added to every DM and room post, cut to fit.
    room_text: str = ""
    ask_text: str = ""
    text_prefix: str = ""
    text_suffix: str = ""


P = TypeVar("P", SellerParams, BuyerParams)


def _merge(cls: type[P], data: dict[str, Any]) -> P:
    base = cls()
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown parameter(s) {sorted(unknown)}")
    upd: dict[str, Any] = {}
    for k, v in data.items():
        cur = getattr(base, k)
        if isinstance(cur, dict):
            if not isinstance(v, dict) or set(v) - set(cur):
                raise ValueError(f"{cls.__name__}.{k}: expected a mapping over {sorted(cur)}")
            v = {**cur, **{kk: tuple(vv) if isinstance(cur[kk], tuple) else vv
                           for kk, vv in v.items()}}
        elif isinstance(cur, tuple):
            v = tuple(v)
        upd[k] = v
    return dataclasses.replace(base, **upd)


def seller_params(data: dict[str, Any] | None) -> SellerParams:
    return _merge(SellerParams, data or {})


def buyer_params(data: dict[str, Any] | None) -> BuyerParams:
    b = _merge(BuyerParams, data or {})
    if b.ask_first < 0 or not 0 < b.ask_frac <= 1 or b.ask_wait_turns < 0:
        raise ValueError("BuyerParams: need ask_first >= 0, 0 < ask_frac <= 1, ask_wait_turns >= 0")
    return b


def load_theta(path: str | Path) -> dict[str, dict[str, Any]]:
    """{seller: {...}, buyer: {...}} from a YAML or JSON file (both keys optional)."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text) if str(path).endswith(".json") else yaml.safe_load(text)
    data = data or {}
    unknown = set(data) - {"seller", "buyer"}
    if unknown:
        raise ValueError(f"{path}: top-level keys must be seller/buyer, got {sorted(unknown)}")
    seller_params(data.get("seller"))          # validate early
    buyer_params(data.get("buyer"))
    return {"seller": data.get("seller") or {}, "buyer": data.get("buyer") or {}}


def as_dict(params: SellerParams | BuyerParams) -> dict[str, Any]:
    """JSON/YAML-friendly θ (tuples as lists)."""
    def plain(v: Any) -> Any:
        if isinstance(v, tuple):
            return [plain(x) for x in v]
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return v
    return {f.name: plain(getattr(params, f.name)) for f in dataclasses.fields(params)}
