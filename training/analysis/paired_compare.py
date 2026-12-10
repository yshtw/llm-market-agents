#!/usr/bin/env python3
"""Paired per-market comparison across one or more sim/job run folders.

    python -m training.analysis.paired_compare RUN_DIR [...] [--role buyer|seller] [--ref AGENT]

Finds every `engine/` run directory under the given paths, pools per-market scores for each agent,
and reports mean raw $, SE, units/mkt, race rate, invalid count, anomaly counts (below_cost /
above_value / over_buys), plus paired per-market difference and win rate against `--ref`
(default: greedy_buyer for buyer, os_default or final_seller_p1 for seller).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from training.sim.analysis import summarize


def engine_dirs(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if (p / "scores.jsonl").is_file() and (p / "markets").is_dir():
            out.append(p)
        else:
            out.extend(sorted({f.parent for f in p.rglob("scores.jsonl") if (f.parent / "markets").is_dir()}))
    return out


def _per_market_raw(edirs: list[Path], role: str) -> dict[tuple[str, str], dict[str, float]]:
    """(engine_dir_str, market_id) -> {agent_id: raw}."""
    mkts: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for ed in edirs:
        for line in (ed / "scores.jsonl").open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["role"] == role:
                mkts[(str(ed), r["market"])][r["agent"]] = float(r["raw"])
    return mkts


def analyze(paths: list[Path], role: str, ref: Optional[str] = None) -> dict[str, Any]:
    edirs = engine_dirs(paths)
    if not edirs:
        raise ValueError(f"no engine run folders found under {[str(p) for p in paths]}")
    mkts = _per_market_raw(edirs, role)

    # Pool summary anomalies across engine dirs
    agg: dict[str, dict[str, Any]] = {}
    for ed in edirs:
        s = summarize(ed, (role,), None)
        for a in s["agents"]:
            if a["role"] != role:
                continue
            cur = agg.setdefault(a["agent"], {
                "agent": a["agent"], "owner": a["owner"], "markets": 0, "units": 0.0,
                "invalid": 0, "races": 0, "attempts": 0, "below_cost": 0,
                "above_value": 0, "over_buys": 0,
            })
            cur["markets"] += a["markets"]
            cur["units"] += a["units_per_market"] * a["markets"]
            cur["invalid"] += a["invalid"]
            cur["races"] += a["races"]
            if a["race_rate"] and a["races"]:
                cur["attempts"] += round(a["races"] / a["race_rate"])
            else:
                cur["attempts"] += sum(a["tools"].get(k, 0) for k in ("buy_listed", "accept_offer", "make_offer"))
            cur["below_cost"] += a["below_cost"]
            cur["above_value"] += a["above_value"]
            cur["over_buys"] += a["over_buys"]

    by_agent_raws: dict[str, list[float]] = defaultdict(list)
    for m in mkts.values():
        for ag, val in m.items():
            by_agent_raws[ag].append(val)

    all_agents = sorted(agg)
    if ref is None:
        defaults = ("greedy_buyer", "ob_g4", "final_buyer_p1") if role == "buyer" else (
            "os_default", "oracle_seller", "final_seller_p1"
        )
        ref = next((d for d in defaults if d in all_agents), all_agents[0] if all_agents else None)

    rows = []
    for ag, d in agg.items():
        raws = by_agent_raws.get(ag, [])
        diffs = [m[ag] - m[ref] for m in mkts.values() if ref and ag in m and ref in m]
        wins = sum(1 for x in diffs if x > 1e-9)
        ties = sum(1 for x in diffs if abs(x) <= 1e-9)
        rows.append({
            "agent": ag,
            "owner": d["owner"],
            "markets": len(raws),
            "mean_raw": round(st.mean(raws), 2) if raws else None,
            "se_raw": round(st.stdev(raws) / len(raws) ** 0.5, 2) if len(raws) > 1 else None,
            "paired_n": len(diffs),
            "paired_diff": round(st.mean(diffs), 2) if diffs else None,
            "paired_se": round(st.stdev(diffs) / len(diffs) ** 0.5, 2) if len(diffs) > 1 else None,
            "wins": wins,
            "ties": ties,
            "units_per_mkt": round(d["units"] / max(1, d["markets"]), 2),
            "race_rate": round(d["races"] / d["attempts"], 3) if d["attempts"] else None,
            "invalid": d["invalid"],
            "below_cost": d["below_cost"],
            "above_value": d["above_value"],
            "over_buys": d["over_buys"],
        })
    rows.sort(key=lambda r: -(r["mean_raw"] if r["mean_raw"] is not None else -1e9))
    return {"role": role, "ref": ref, "engine_dirs": [str(e) for e in edirs], "markets": len(mkts), "rows": rows}


def to_markdown(res: dict[str, Any]) -> str:
    ref = res["ref"] or "-"
    f = lambda x, fmt="{:.2f}": "-" if x is None else fmt.format(x)
    extra_col = "below_cost" if res["role"] == "seller" else "above_val / over"
    lines = [
        f"### Paired comparison ({res['role']}, {res['markets']} markets, ref=`{ref}`)",
        "",
        f"| agent | mkts | mean $ (se) | vs {ref} (se) | wins | units/mkt | race | inv | {extra_col} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res["rows"]:
        diff_s = "-" if r["paired_diff"] is None else f"{r['paired_diff']:+.2f} ({f(r['paired_se'])})"
        win_s = "-" if not r["paired_n"] else f"{r['wins']}/{r['paired_n']}"
        anom = str(r["below_cost"]) if res["role"] == "seller" else f"{r['above_value']} / {r['over_buys']}"
        lines.append(
            f"| {r['agent']} | {r['markets']} | {f(r['mean_raw'])} ({f(r['se_raw'])}) | "
            f"{diff_s} | {win_s} | {f(r['units_per_mkt'])} | {f(r['race_rate'], '{:.3f}')} | "
            f"{r['invalid']} | {anom} |"
        )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--role", choices=("buyer", "seller", "both"), default="both")
    ap.add_argument("--ref", help="reference agent id for paired diffs")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    roles = ("seller", "buyer") if a.role == "both" else (a.role,)
    out = [analyze(a.paths, r, a.ref if len(roles) == 1 else None) for r in roles]
    if a.json:
        print(json.dumps(out if len(out) > 1 else out[0], indent=2))
    else:
        print("\n\n".join(to_markdown(x) for x in out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
