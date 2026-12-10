#!/usr/bin/env python3
"""Random search with successive halving over the oracle's θ, on paired seeds.

    python -m training.sim.tune --config training/configs/tune_seller_mock.yaml

Tune config:
    name: tune_seller_mock
    sim: training/configs/sim_phase1_mock.yaml   # market shape(s) and opponents; its θ is the base
    role: seller                                 # which part of θ is searched
    targets: [oracle_seller]                     # oracle seat ids that get the candidate θ
    objective: raw          # raw | ratio | maximin_raw | maximin_ratio (over the sim's mixes)
    candidates: 16                               # candidate 0 is the base θ itself
    seed: 0                                      # sampling seed
    rungs: [1, 2, 4]                             # sim seeds per rung; the top half survives a rung
    space:                                       # dotted keys into θ[role]
      start_frac.monopoly: [0.8, 1.0]            # uniform float in [lo, hi]
      reprice_threshold: {choice: [0.03, 0.05, 0.1]}

Every candidate of a rung plays the same seeds (paired comparison), with the same opponents.
Objectives, per target agent and mix: `raw` (mean raw score) or `ratio` (raw / median
same-role reference raw over the run), averaged over mixes, or their worst case over mixes
(`maximin_*`). A candidate whose oracle broke an invariant (checks_ok false) ranks last. Writes leaderboard.{json,md}
and best_theta.yaml into the tune folder.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import yaml

from training.oracle.params import buyer_params, load_theta, seller_params
from training.sim.run_sim import ROOT, load_config, run_sim


def sample(space: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """One point of the search space as a nested θ-part override."""
    out: dict[str, Any] = {}
    for key, dom in space.items():
        if isinstance(dom, dict) and "choice" in dom:
            v = rng.choice(dom["choice"])
        else:
            lo, hi = dom
            v = round(rng.uniform(lo, hi), 4)
        node = out
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = v
    return out


def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


OBJECTIVES = ("raw", "ratio", "maximin_raw", "maximin_ratio")


def evaluate(sim_cfg: dict[str, Any], role: str, targets: list[str], theta_part: dict[str, Any],
             seeds: int, objective: str, out: Path) -> dict[str, Any]:
    """Play the sim (every mix) with `theta_part` on the target oracle seats; score it."""
    cfg = copy.deepcopy(sim_cfg)
    cfg["seeds"] = seeds
    cfg["save_trajectories"] = False
    seat_lists = ([m[side] for m in cfg["mixes"].values() for side in ("sellers", "buyers")]
                  if "mixes" in cfg else [cfg["sellers"], cfg["buyers"]])
    for seats in seat_lists:
        for e in seats:
            if e.get("oracle") == role and e.get("id", f"oracle_{role}") in targets:
                e["params"] = _merge(theta_part, e.get("params") or {})
    s = run_sim(cfg, out, quiet=True)
    rows = [r for r in s["league"]["rows"] if r["role"] == role and r["agent"] in targets]
    if not rows:
        raise ValueError(f"no target agent {targets} of role {role} in the sim")
    key = "ratio" if objective.endswith("ratio") else "mean_raw"
    vals = [r[key] for r in rows]
    if any(v is None for v in vals):
        raise ValueError("objective `ratio` needs reference agents of the tuned role in the sim")
    metric = min(vals) if objective.startswith("maximin") else sum(vals) / len(vals)
    return {"metric": metric if s["checks_ok"] else float("-inf"),
            "mean_raw": round(sum(r["mean_raw"] for r in rows) / len(rows), 2),
            "per_mix": {r["mix"]: r[key] for r in rows}, "checks_ok": s["checks_ok"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    tcfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    role = tcfg["role"]
    objective = tcfg.get("objective", "raw")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    targets = tcfg.get("targets", [f"oracle_{role}"])
    sim_cfg = load_config(ROOT / tcfg["sim"])
    base = (load_theta(ROOT / sim_cfg["theta"]) if sim_cfg.get("theta") else {"seller": {}, "buyer": {}})[role]
    check = seller_params if role == "seller" else buyer_params
    rng = random.Random(f"tune:{tcfg.get('seed', 0)}")
    cands = [base] + [_merge(base, sample(tcfg["space"], rng)) for _ in range(tcfg["candidates"] - 1)]
    for c in cands:
        check(c)                                   # fail fast on a bad search space
    out = Path(args.out) if args.out else ROOT / "training/runs" / f"{tcfg['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    alive = list(range(len(cands)))
    board: dict[int, dict[str, Any]] = {i: {"candidate": i, "theta": cands[i], "rungs": {}} for i in alive}
    for rung, seeds in enumerate(tcfg["rungs"]):
        for i in alive:
            res = evaluate(sim_cfg, role, targets, cands[i], seeds, objective,
                           out / f"rung{rung}" / f"cand{i:03d}")
            board[i]["rungs"][str(seeds)] = res
            print(f"rung {rung} ({seeds} seeds) cand {i}: {objective} {res['metric']:.3f} "
                  f"raw {res['mean_raw']:.2f} checks {'ok' if res['checks_ok'] else 'FAILED'}", flush=True)
        alive.sort(key=lambda i: -board[i]["rungs"][str(seeds)]["metric"])
        if rung < len(tcfg["rungs"]) - 1:
            alive = alive[:max(1, len(alive) // 2)]
    final = str(tcfg["rungs"][-1])
    ranked = alive + sorted((i for i in board if i not in alive),
                            key=lambda i: -max(r["metric"] for r in board[i]["rungs"].values()))
    rows = [board[i] for i in ranked]
    (out / "leaderboard.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    lines = [f"# Tune {tcfg['name']} ({role}, sim {tcfg['sim']})", "",
             f"objective: {objective} over targets {targets}", "",
             "| rank | cand | " + " | ".join(f"{objective} @{s} seeds" for s in tcfg["rungs"]) + " | theta |",
             "|---:|---:|" + "---:|" * len(tcfg["rungs"]) + "---|"]
    for k, r in enumerate(rows, 1):
        cells = [f"{r['rungs'][str(s)]['metric']:.3f}" if str(s) in r["rungs"] else "-" for s in tcfg["rungs"]]
        lines.append(f"| {k} | {r['candidate']} | " + " | ".join(cells) + f" | `{json.dumps(r['theta'])}` |")
    (out / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best = board[alive[0]]
    (out / "best_theta.yaml").write_text(yaml.safe_dump({role: best["theta"]}, sort_keys=False),
                                         encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"best: candidate {best['candidate']} {objective} {best['rungs'][final]['metric']:.3f}; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
