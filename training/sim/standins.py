"""Rule-based stand-ins for the reference and base-model LLM agents in mock runs.

Each policy is driven only by a profile fitted from logged live games
(training/sim/fit_standins.py -> training/configs/standins.yaml) and a seeded rng.
`register()` adds them to the engine's scripted-policy registry; a seat is
`controller: scripted, strategy: ref_buyer | ref_seller, params: {profile: <name>}`
(optional `profiles_path`; `profile` may also be the profile dict itself).
"""

from __future__ import annotations

import bisect
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from adlmarket.policies import Decision, Policy
from training.sim.fit_standins import buyer_candidates, persona

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "training" / "configs" / "standins.yaml"


@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, dict[str, Any]]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_profiles(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    return _load(str(path or PROFILES))


def _profile(params: dict[str, Any]) -> dict[str, Any]:
    prof = params["profile"]
    if isinstance(prof, dict):
        return prof
    return load_profiles(params.get("profiles_path"))[prof]


def _pick_rank(rng: random.Random, dist: list[float], n: int) -> int:
    """0-based index into n ranked options: buckets 1..k-1, the last bucket = uniform deeper."""
    k = rng.choices(range(len(dist)), weights=dist)[0] if sum(dist) > 0 else 0
    if k == len(dist) - 1 and n > k:
        k = rng.randrange(k, n)
    return min(k, n - 1)


def _sample_q(rng: random.Random, q: list[float]) -> float:
    """Inverse-CDF sample, piecewise linear between the fitted quantile points."""
    if len(q) == 1:
        return q[0]
    x = rng.random() * (len(q) - 1)
    i = min(int(x), len(q) - 2)
    return q[i] + (q[i + 1] - q[i]) * (x - i)


def _seed(kind: str, agent: Any, situation: dict[str, Any]) -> str:
    own = situation.get("your_unit_cost") or situation.get("your_utility_per_unit") or {}
    return (f"{kind}:{agent.id}:{situation.get('your_id')}:{sorted(own.items())}:"
            f"{sorted((situation.get('your_stock') or {}).items())}")


class RefBuyer(Policy):
    """Buys the cheapest listing of a product, picked by sampled surplus rank (see module doc)."""

    def __init__(self, agent: Any, situation: dict[str, Any], spec: Any):
        self.id = agent.id
        self.p = _profile(agent.params)
        self.rng = random.Random(_seed("ref_buyer", agent, situation))

    def _accept(self, ratio: float) -> float:
        bins, acc = self.p["ratio_bins"], self.p["accept"]
        i = min(max(bisect.bisect_right(bins, ratio) - 1, 0), len(acc) - 1)
        return acc[i]

    def decide(self, obs: dict[str, Any]) -> Decision:
        valued, unvalued = buyer_candidates(obs)
        if not valued and not unvalued:
            return Decision("wait", {})
        if self.rng.random() < self.p["p_wait"]:
            return Decision("wait", {})
        if unvalued and self.rng.random() < self.p.get("p_novalue", 0.0):
            x = unvalued[0]
            return Decision("buy_listed", {"seller_id": x["seller"], "product_id": x["product_id"], "qty": 1})
        if not valued:
            return Decision("wait", {})
        nxt = obs["you"]["utility_of_next_unit"]
        best = min(x["price"] / nxt[x["product_id"]] for x in valued)
        if self.rng.random() >= self._accept(best):
            return Decision("wait", {})
        x = valued[_pick_rank(self.rng, self.p["rank_dist"], len(valued))]
        return Decision("buy_listed", {"seller_id": x["seller"], "product_id": x["product_id"], "qty": 1})


class RefSeller(Policy):
    """Lists products one by one in the profile's order, then re-sets / cuts its listings."""

    def __init__(self, agent: Any, situation: dict[str, Any], spec: Any):
        self.id = agent.id
        self.p = _profile(agent.params)
        self.rng = random.Random(_seed("ref_seller", agent, situation))
        self.cost = {k: float(v) for k, v in situation["your_unit_cost"].items()}
        self.low_cost = {k: float(v) for k, v in (situation.get("your_low_grade_unit_cost") or {}).items()}
        floor = situation.get("your_minimum_price") or {}
        self.floor = {k: float(v) for k, v in floor.items()}
        self.listed: dict[str, str] = {}                # pid -> grade it was listed in

    def _unit(self, pid: str, grade: str) -> float:
        return self.low_cost[pid] if grade == "low" else self.cost[pid]

    def _price(self, pid: str, grade: str, price: float) -> float:
        unit = self._unit(pid, grade)
        if price < unit and self.rng.random() >= self.p.get("p_below_cost", 0.0):
            price = unit
        return round(max(price, self.floor.get(pid, 0.0), 0.01), 2)

    def _args(self, pid: str, price: float, grade: str) -> dict[str, Any]:
        return {"product_id": pid, "price": price, **({"grade": "low"} if grade == "low" else {})}

    def decide(self, obs: dict[str, Any]) -> Decision:
        stock = {k for k, q in obs["you"]["stock"].items() if q > 0 and k in self.cost}
        if not stock or self.rng.random() < self.p["p_wait"]:
            return Decision("wait", {})
        mine = {l["product_id"]: l["price"] for l in obs.get("board", [])
                if l["seller"] == self.id and l["product_id"] in stock}
        unlisted = sorted(k for k in stock if k not in self.listed and k not in mine)
        if unlisted and (not mine or self.rng.random() < self.p["p_new"]):
            pid = unlisted[_pick_rank(self.rng, self.p["order_dist"], len(unlisted))]
            grade = "low" if pid in self.low_cost and self.rng.random() < self.p.get("p_low", 0.0) else "high"
            self.listed[pid] = grade
            price = self._price(pid, grade, self._unit(pid, grade) * _sample_q(self.rng, self.p["markup_q"]))
            return Decision("set_price", self._args(pid, price, grade))
        if not mine:
            return Decision("wait", {})
        pid = self.rng.choice(sorted(mine))
        grade = self.listed.get(pid, "high")
        old = mine[pid]
        u = self.rng.random()
        if u < self.p["p_cut"]:
            price = self._price(pid, grade, old * (1 - _sample_q(self.rng, self.p["cut_q"])))
            price = min(price, old)
        elif u < self.p["p_cut"] + self.p.get("p_up", 0.0):
            price = round(old * (1 + _sample_q(self.rng, self.p["up_q"])), 2)
        else:
            price = old
        return Decision("set_price", self._args(pid, price, grade))


STRATEGIES = {"ref_buyer": lambda agent, sit, spec: RefBuyer(agent, sit, spec),
              "ref_seller": lambda agent, sit, spec: RefSeller(agent, sit, spec)}


def register() -> None:
    from adlmarket.policies import SCRIPTED
    SCRIPTED.update(STRATEGIES)


__all__ = ["RefBuyer", "RefSeller", "STRATEGIES", "register", "load_profiles"]
