#!/usr/bin/env python3
"""Fit rule-based stand-in profiles for the LLM agents from logged live games.

    python -m training.sim.fit_standins results/gpubox/0009_g0_p1_par3 ... \
        --out training/configs/standins.yaml

Reads every engine/markets/*/events.jsonl under the given run dirs and writes one profile
per agent persona (copy suffix stripped: ta_buyer_p1_4 -> ta_buyer_p1) of the reference
(`ta_*`) and base-model (`example_student_*`) agents. The profiles drive
training/sim/standins.py (RefBuyer / RefSeller); every number is a frequency or a quantile
measured on the persona's own turns, `n` is the number of turns fitted.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import yaml

PERSONA = re.compile(r"^(ta|example_student)_(seller|buyer)_p\d+$")
RATIO_BINS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]   # price / value of the best candidate
QS = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]                # markup / change quantiles kept
RANKS = 4            # surplus rank buckets 1..RANKS-1, then "RANKS or deeper" (uniform)
ORDER_RANKS = 5      # same for the listing order of new products


def persona(agent_id: str) -> str:
    """ta_buyer_p1_4 -> ta_buyer_p1 (copies carry a numeric suffix)."""
    return re.sub(r"_(p\d+)_\d+$", r"_\1", agent_id)


def ratio_bin(x: float) -> int:
    for i in range(len(RATIO_BINS) - 1):
        if x < RATIO_BINS[i + 1]:
            return i
    return len(RATIO_BINS) - 2


def quantiles(v: list[float]) -> list[float]:
    v = sorted(v)
    if not v:
        return []
    return [round(v[min(len(v) - 1, int(q * len(v)))], 4) for q in QS]


def _dist(c: Counter, k: int) -> list[float]:
    tot = sum(c.values())
    return [round(c[i] / tot, 4) if tot else (1.0 if i == 1 else 0.0) for i in range(1, k + 1)]


def _events(roots: list[str]) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    for root in roots:
        for f in sorted(glob.glob(str(Path(root) / "**" / "events.jsonl"), recursive=True)):
            with open(f, encoding="utf-8") as fh:
                yield f, [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- buyers

def buyer_candidates(o: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """(valued, unvalued): cheapest in-stock listing per product the buyer can afford;
    valued ones also priced at most the next unit's value, sorted by surplus (best first)."""
    nxt, cash = o["you"]["utility_of_next_unit"], o["you"]["cash"]
    cheap: dict[str, dict] = {}
    for x in o.get("board", []):
        if x["in_stock"] > 0 and (x["product_id"] not in cheap or x["price"] < cheap[x["product_id"]]["price"]):
            cheap[x["product_id"]] = x
    valued, unvalued = [], []
    for pid, x in cheap.items():
        v = nxt.get(pid, 0) or 0
        if x["price"] > cash:
            continue
        if v <= 0:
            unvalued.append(x)
        elif x["price"] <= v:
            valued.append(x)
    valued.sort(key=lambda x: (-(nxt[x["product_id"]] - x["price"]), x["product_id"], x["seller"]))
    unvalued.sort(key=lambda x: (x["price"], x["product_id"], x["seller"]))
    return valued, unvalued


def fit_buyers(turns: dict[str, list[dict]]) -> dict[str, dict]:
    out = {}
    for name, rows in sorted(turns.items()):
        exp, buys = Counter(), Counter()
        rank, nov_exp, nov_buy = Counter(), 0, 0
        for r in rows:
            o, a = r["observation"], r["args"] if r["tool"] == "buy_listed" else {}
            valued, unvalued = buyer_candidates(o)
            nxt = o["you"]["utility_of_next_unit"]
            pid = a.get("product_id")
            bought_novalue = bool(a) and (nxt.get(pid, 0) or 0) <= 0
            if unvalued:
                nov_exp += 1
                nov_buy += bought_novalue
            if not valued or bought_novalue:
                continue
            best = min(x["price"] / nxt[x["product_id"]] for x in valued)
            b = ratio_bin(best)
            exp[b] += 1
            ids = [x["product_id"] for x in valued]
            if a and pid in ids:
                buys[b] += 1
                rank[min(ids.index(pid) + 1, RANKS)] += 1
        rates = [buys[i] / exp[i] if exp[i] else None for i in range(len(RATIO_BINS) - 1)]
        top = max((x for i, x in enumerate(rates) if x is not None and exp[i] >= 20), default=1.0) or 1.0
        accept = [round(min(1.0, x / top), 4) if x is not None else 0.0 for x in rates]
        p_wait = round(1 - top, 4)
        out[name] = {"role": "buyer", "n": len(rows), "p_wait": p_wait,
                     "p_novalue": round(min(1.0, nov_buy / nov_exp / max(1e-9, 1 - p_wait)), 4) if nov_exp else 0.0,
                     "rank_dist": _dist(rank, RANKS), "ratio_bins": list(RATIO_BINS), "accept": accept,
                     "n_buys": sum(buys.values()) + nov_buy}
    return out


# ---------------------------------------------------------------- sellers

def fit_sellers(markets: list[tuple[dict, list[dict]]]) -> dict[str, dict]:
    D: dict[str, dict] = defaultdict(lambda: dict(n=0, wait=0, new=0, re=0, same=0, cut=0, up=0, cuts=[], ups=[],
                                                  markup=[], below=0, sp=0, low=0, low_opp=0, order=Counter(),
                                                  markets=0))
    for start, rows in markets:
        init = start["initial"]
        cost = {s["id"]: {k: v / 100 for k, v in s["cost"].items()} for s in init["sellers"]}
        low = {s["id"]: {k: v / 100 for k, v in (s.get("low_cost") or {}).items()} for s in init["sellers"]}
        cur: dict[str, dict[str, float]] = defaultdict(dict)
        seen = set()
        for r in rows:
            aid = r["agent"]
            d = D[persona(aid)]
            if aid not in seen:
                seen.add(aid)
                d["markets"] += 1
            d["n"] += 1
            if r["tool"] != "set_price":
                d["wait"] += 1
                continue
            if not (r.get("result") or {}).get("ok"):
                continue
            g = r["args"]
            pid, p = g["product_id"], g["price"]
            is_low = g.get("grade") == "low" and pid in low[aid]
            unit = low[aid][pid] if is_low else cost[aid][pid]
            d["sp"] += 1
            d["below"] += p < unit - 1e-9
            if pid in cur[aid]:
                d["re"] += 1
                old = cur[aid][pid]
                if p > old + 1e-9:
                    d["up"] += 1
                    d["ups"].append(p / old - 1)
                elif p < old - 1e-9:
                    d["cut"] += 1
                    d["cuts"].append(1 - p / old)
                else:
                    d["same"] += 1
            else:
                d["new"] += 1
                d["markup"].append(p / unit)
                if pid in low[aid]:
                    d["low_opp"] += 1
                    d["low"] += is_low
                stock = r["observation"]["you"]["stock"]
                unlisted = sorted(k for k, q in stock.items() if q > 0 and k not in cur[aid])
                if pid in unlisted:
                    d["order"][min(unlisted.index(pid) + 1, ORDER_RANKS)] += 1
            cur[aid][pid] = p
    out = {}
    for name, d in sorted(D.items()):
        if not d["n"]:
            continue
        re_n = max(1, d["re"])
        out[name] = {"role": "seller", "n": d["n"], "p_wait": round(d["wait"] / d["n"], 4),
                     "p_new": round(d["new"] / max(1, d["new"] + d["re"]), 4),
                     "distinct_per_market": round(d["new"] / max(1, d["markets"]), 2),
                     "p_same": round(d["same"] / re_n, 4), "p_cut": round(d["cut"] / re_n, 4),
                     "p_up": round(d["up"] / re_n, 4),
                     "cut_q": quantiles(d["cuts"]) or [0.05], "up_q": quantiles(d["ups"]) or [0.05],
                     "markup_q": quantiles(d["markup"]) or [1.5],
                     "p_below_cost": round(d["below"] / max(1, d["sp"]), 4),
                     "p_low": round(d["low"] / d["low_opp"], 4) if d["low_opp"] else 0.0,
                     "order_dist": _dist(d["order"], ORDER_RANKS)}
    return out


def fit(roots: list[str]) -> dict[str, dict]:
    buyer_turns: dict[str, list[dict]] = defaultdict(list)
    seller_markets: list[tuple[dict, list[dict]]] = []
    for _, events in _events(roots):
        start = next((e for e in events if e.get("type") == "market_start"), None)
        turns = [e for e in events if e.get("type") == "turn" and PERSONA.match(persona(e["agent"]))]
        for e in turns:
            if e["role"] == "buyer":
                buyer_turns[persona(e["agent"])].append(e)
        sellers = [e for e in turns if e["role"] == "seller"]
        if start and sellers:
            seller_markets.append((start, sellers))
    return {**fit_sellers(seller_markets), **fit_buyers(buyer_turns)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run dirs (searched recursively for events.jsonl)")
    ap.add_argument("--out", default="training/configs/standins.yaml")
    args = ap.parse_args()
    profiles = fit(args.runs)
    head = ("# Stand-in profiles fitted by training/sim/fit_standins.py from:\n"
            + "".join(f"#   {r}\n" for r in args.runs))
    Path(args.out).write_text(head + yaml.safe_dump(profiles, sort_keys=True, default_flow_style=None),
                              encoding="utf-8")
    for k, v in profiles.items():
        print(k, {x: y for x, y in v.items() if not isinstance(y, list)})


if __name__ == "__main__":
    main()
