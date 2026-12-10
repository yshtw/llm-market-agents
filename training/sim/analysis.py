"""Summaries of an engine run folder: scores, the phase grade, turn use and anomalies.

Reads only what the engine writes (scores.jsonl, markets/*/final.json and transcript.jsonl)
and reuses adlmarket.report.standings for the grade (reference agents of the graded role are the
anchors; copies such as ta_seller_p1_2 count as their reference, as in the evaluation).

Per agent (copies of one agent pooled as in standings):
  raw / normalized     engine scores, mean over markets (+ standard error of raw)
  invalid              turns without a valid effect (rejected calls, harness errors), except
  races                buys / accepts / offers that passed on the visible state but lost the
                       last unit to an action applied earlier in the same turn (no_stock);
                       race_rate = races / (buy_listed + accept_offer + make_offer calls)
  tools                how the agent used its turns
  below_cost           units sold below the delivered grade's unit cost
  above_value          units bought above what one more high-grade unit was worth to the buyer
  over_buys            units bought when even a high-grade unit was worth nothing more to the
                       buyer (a low-grade delivery that adds nothing is a lost quality gamble,
                       not an over-buy)
"""

from __future__ import annotations

import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from adlmarket.config import GradingSpec
from adlmarket.report import _ta_base, standings

RACE_TOOLS = ("buy_listed", "accept_offer", "make_offer")   # stock taken earlier in the same turn


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def _utility(table: list[int], grades: list[str], low_utility: float) -> int:
    """As the engine values held units: high grades fill the table first (market.py:685)."""
    order = sorted(grades, key=lambda g: g == "low")
    return sum(round(table[k] * (low_utility if g == "low" else 1.0))
               for k, g in enumerate(order) if k < len(table))


def summarize(run_dir: Path, graded_roles: tuple[str, ...],
              grading: Optional[GradingSpec]) -> dict[str, Any]:
    """One engine run folder (one opponent mix): per-agent scores, turn use and anomalies,
    and with `grading` the phase grade of every non-reference agent of the graded roles."""
    run_dir = Path(run_dir)
    rows = _jsonl(run_dir / "scores.jsonl")
    ta_ids = {r["agent"] for r in rows if r["owner"] == "ta"}
    base = {r["agent"]: (_ta_base(r["agent"], ta_ids) if r["owner"] == "ta" else r["agent"]) for r in rows}
    agg: dict[str, dict[str, Any]] = {}
    for r in rows:
        a = agg.setdefault(base[r["agent"]], {
            "agent": base[r["agent"]], "role": r["role"], "owner": r["owner"], "raws": [],
            "norms": [], "units": 0, "invalid": 0, "races": 0, "errors": Counter(),
            "tools": Counter(), "below_cost": 0, "above_value": 0, "over_buys": 0})
        a["raws"].append(r["raw"])
        if r["normalized"] is not None:
            a["norms"].append(r["normalized"])
        a["units"] += r.get("units_traded", 0)

    for mdir in sorted((run_dir / "markets").glob("*")):
        final = json.loads((mdir / "final.json").read_text(encoding="utf-8"))
        for t in _jsonl(mdir / "transcript.jsonl"):
            a = agg.get(base.get(t["agent"], t["agent"]))
            if a is None:
                continue
            a["tools"][t.get("tool") or "none"] += 1
            res = t.get("result") or {}
            if not res.get("ok"):
                if res.get("error") == "no_stock" and t.get("tool") in RACE_TOOLS:
                    a["races"] += 1
                else:
                    a["invalid"] += 1
                    a["errors"][res.get("error", "?")] += 1
        sellers = {s["id"]: s for s in final["sellers"]}
        buyers = {b["id"]: b for b in final["buyers"]}
        low_utility = final["schema"]["low_utility"]
        held: dict[tuple[str, str], list[str]] = defaultdict(list)
        for tr in final["trades"]:              # in execution order
            s, b = sellers[tr["seller"]], buyers[tr["buyer"]]
            cost = s["low_cost"][tr["product"]] if tr["grade"] == "low" else s["cost"][tr["product"]]
            if tr["price"] < cost and tr["seller"] in base:
                agg[base[tr["seller"]]]["below_cost"] += tr["qty"]
            table = b["utility"][tr["product"]]
            grades = held[(tr["buyer"], tr["product"])]
            for _ in range(tr["qty"]):
                before = _utility(table, grades, low_utility)
                if_high = _utility(table, grades + ["high"], low_utility) - before
                grades.append(tr["grade"])
                if tr["buyer"] not in base:
                    continue
                if if_high <= 0:                # not even a high-grade unit was worth anything
                    agg[base[tr["buyer"]]]["over_buys"] += 1
                elif tr["price"] > if_high:
                    agg[base[tr["buyer"]]]["above_value"] += 1

    agents = []
    for a in agg.values():
        attempts = sum(a["tools"].get(k, 0) for k in RACE_TOOLS)
        agents.append({
            "agent": a["agent"], "role": a["role"], "owner": a["owner"], "markets": len(a["raws"]),
            "mean_raw": round(st.mean(a["raws"]), 2),
            "se_raw": round(st.stdev(a["raws"]) / len(a["raws"]) ** 0.5, 2) if len(a["raws"]) > 1 else None,
            "mean_normalized": round(st.mean(a["norms"]), 4) if a["norms"] else None,
            "units_per_market": round(a["units"] / len(a["raws"]), 2),
            "invalid": a["invalid"], "errors": dict(a["errors"]), "races": a["races"],
            "race_rate": round(a["races"] / attempts, 3) if attempts else None,
            "tools": dict(a["tools"].most_common()),
            "below_cost": a["below_cost"], "above_value": a["above_value"], "over_buys": a["over_buys"]})
    agents.sort(key=lambda x: (x["role"], -x["mean_raw"]))
    anchors: dict[str, Any] = {}
    if grading is not None:
        stand = standings(rows, grading, graded_roles)
        grades = {(s["owner"], s["role"]): s.get("grade") for s in stand["students"]}
        for a in agents:
            if a["owner"] != "ta" and a["role"] in graded_roles:
                a["grade"] = grades.get((a["owner"], a["role"]))
        anchors = stand["anchors"]
    return {"graded_roles": list(graded_roles), "markets": len(list((run_dir / "markets").glob("*"))),
            "anchors": anchors, "agents": agents, "checks_ok": checks_ok(agents),
            "run_dir": str(run_dir)}


def checks_ok(agents: list[dict[str, Any]]) -> bool:
    """No oracle agent made an invalid call or a below-cost / above-value / useless trade."""
    return all(a["invalid"] == 0 and a["below_cost"] == 0 and a["above_value"] == 0
               and a["over_buys"] == 0 for a in agents if a["owner"] == "oracle")


def league(mixes: dict[str, dict[str, Any]], graded_roles: tuple[str, ...]) -> dict[str, Any]:
    """Per agent and opponent mix, plus each agent's mean and worst case over mixes.

    `ratio` = raw / the median of the same-role reference agents' mean raw scores over the whole
    run (all mixes pooled, copies counted as their reference): steadier than the per-economy
    anchor line, whose two anchors are often only a few dollars apart."""
    ta: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    for s in mixes.values():
        for a in s["agents"]:
            if a["owner"] == "ta":
                ta[(a["role"], a["agent"])].append((a["mean_raw"], a["markets"]))
    median: dict[str, Optional[float]] = {}
    for role in ("seller", "buyer"):
        means = [sum(m * n for m, n in v) / sum(n for _, n in v) for (r, _), v in ta.items() if r == role]
        median[role] = round(st.median(means), 2) if means else None
    rows = []
    for mix, s in mixes.items():
        for a in s["agents"]:
            med = median[a["role"]]
            rows.append({"mix": mix, **{k: a[k] for k in ("agent", "role", "owner", "markets", "mean_raw",
                                                          "se_raw", "units_per_market", "invalid", "races",
                                                          "race_rate")},
                         "grade": a.get("grade"),
                         "ratio": round(a["mean_raw"] / med, 3) if med else None})
    overall = []
    for key in sorted({(r["role"], r["agent"], r["owner"]) for r in rows}):
        rs = [r for r in rows if (r["role"], r["agent"], r["owner"]) == key]
        ratios = [r["ratio"] for r in rs if r["ratio"] is not None]
        overall.append({"role": key[0], "agent": key[1], "owner": key[2], "mixes": len(rs),
                        "mean_raw": round(st.mean(r["mean_raw"] for r in rs), 2),
                        "min_raw": min(r["mean_raw"] for r in rs),
                        "mean_ratio": round(st.mean(ratios), 3) if ratios else None,
                        "min_ratio": min(ratios) if ratios else None})
    return {"graded_roles": list(graded_roles), "ta_median": median, "rows": rows, "overall": overall,
            "checks_ok": all(s["checks_ok"] for s in mixes.values()),
            "markets": sum(s["markets"] for s in mixes.values())}


def to_markdown(summary: dict[str, Any], title: str) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}"
    m = lambda x: "-" if x is None else f"{x:.2f}"
    lg = summary["league"]
    lines = [f"# Sim: {title}", "",
             f"{lg['markets']} markets in {len(summary['mixes'])} mix(es); graded: "
             f"{', '.join(lg['graded_roles'])}; mock LLM: {summary.get('mock_llm')}; "
             f"oracle checks {'OK' if lg['checks_ok'] else 'FAILED'}; median reference raw: "
             + ", ".join(f"{r} {m(v)}" for r, v in lg["ta_median"].items()), "",
             "## Overall (over mixes)", "",
             "| agent | role | owner | mixes | mean raw $ | worst raw $ | mean ratio | worst ratio |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for o in sorted(lg["overall"], key=lambda o: (o["role"], -o["mean_raw"])):
        lines.append(f"| {o['agent']} | {o['role']} | {o['owner']} | {o['mixes']} | {m(o['mean_raw'])} | "
                     f"{m(o['min_raw'])} | {f(o['mean_ratio'])} | {f(o['min_ratio'])} |")
    for mix, s in summary["mixes"].items():
        lines += ["", f"## Mix `{mix}` ({s['markets']} markets)", ""]
        for role, per_e in (s.get("anchors") or {}).items():
            lines.append(f"grade anchors ({role}s): " + "; ".join(
                f"e{e}: {a['low']['agent']} {a['low']['raw']:.2f} / {a['high']['agent']} {a['high']['raw']:.2f}"
                for e, a in per_e.items()))
            lines.append("")
        ratio = {(r["agent"], r["role"]): r["ratio"] for r in lg["rows"] if r["mix"] == mix}
        lines += ["| agent | role | owner | mkts | raw $ | se | ratio | grade | units/mkt | invalid | races "
                  "| race rate | below cost | above value | over-buys | tools |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for a in s["agents"]:
            tools = ", ".join(f"{k} {v}" for k, v in a["tools"].items())
            lines.append(f"| {a['agent']} | {a['role']} | {a['owner']} | {a['markets']} | {a['mean_raw']:.2f} | "
                         f"{m(a['se_raw'])} | {f(ratio.get((a['agent'], a['role'])))} | {f(a.get('grade'))} | "
                         f"{a['units_per_market']} | {a['invalid']} | {a['races']} | {f(a['race_rate'])} | "
                         f"{a['below_cost']} | {a['above_value']} | {a['over_buys']} | {tools} |")
    return "\n".join(lines) + "\n"
