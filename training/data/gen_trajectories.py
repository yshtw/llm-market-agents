#!/usr/bin/env python3
"""Play sim configs with trajectories on and record each oracle seat's θ and market spec.

    python -m training.data.gen_trajectories --config training/configs/sim_phase1_mock.yaml \
        --out training/data/runs/p1 [--seeds 2] [--random-items 7 [--resample-prices]]

A thin wrapper around training/sim/run_sim.py (its public `load_config` / `run_sim`):
forces `save_trajectories: true` and writes `<out>/render_meta.json` (training/data/seats.py)
next to the sim's own output, which training/data/render.py needs to rebuild each oracle
seat's system prompt (persona of the θ it played) and tool schemas.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Optional

from training.data.seats import SeatRecorder


def generate(cfg: dict[str, Any], out: Path, quiet: bool = True) -> dict[str, Any]:
    from training.sim import run_sim
    cfg = copy.deepcopy(cfg)
    cfg["save_trajectories"] = True
    rec = SeatRecorder()
    rec.install()
    summary = run_sim.run_sim(cfg, Path(out), quiet=quiet)
    rec.write(Path(out))
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    from training.sim import run_sim
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--seed", type=int, help="override the run seed")
    ap.add_argument("--random-items", type=int, metavar="SEED")
    ap.add_argument("--resample-prices", action="store_true")
    a = ap.parse_args(argv)
    cfg = run_sim.load_config(a.config)
    if a.seeds:
        cfg["seeds"] = a.seeds
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.random_items is not None:
        cfg["items"] = {"generate": {"seed": a.random_items, "resample_prices": a.resample_prices}}
        cfg["name"] += f"_items{a.random_items}{'rp' if a.resample_prices else ''}"
    s = generate(cfg, a.out)
    print(f"wrote {a.out} (checks_ok={s.get('checks_ok')}, {s.get('seconds')} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
