#!/usr/bin/env python3
"""Randomized item files in the format of scenarios/public/items_example.json.

    python -m training.sim.make_items --out training/items --count 5 --seed 1 [--resample-prices]

Each file picks which 24 of the 75 catalog items are played and which kind each gets
(5 monopoly, 5 oligopoly, 5 scarce, 5 competitive, 4 balanced), and which 6 of them can be
sold in a low grade. With --resample-prices, every item's cost and value are drawn again by
the documented rule (cost = list x U(0.5, 0.7), value = list x U(1.2, 2.0), whole dollars,
cost >= $1, value >= cost + $1); otherwise the public prices are kept. Deterministic in
(seed, file index).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scenarios" / "public" / "items_example.json"
KIND_COUNTS = {"monopoly": 5, "oligopoly": 5, "scarce": 5, "competitive": 5, "balanced": 4}
LOW_GRADE_ITEMS = 6


def make_items(seed: int, index: int, resample_prices: bool = False,
               base: Path = BASE) -> dict[str, Any]:
    data = json.loads(Path(base).read_text(encoding="utf-8"))
    rng = random.Random(f"items:{seed}:{index}")
    items = []
    for it in data["items"]:
        out = {"id": it["id"], "list_price": it["list_price"],
               "seller_cost": it["seller_cost"], "buyer_value": it["buyer_value"]}
        if resample_prices:
            lp = float(it["list_price"])
            cost = max(1, round(lp * rng.uniform(0.5, 0.7)))
            out["seller_cost"] = cost
            out["buyer_value"] = max(cost + 1, round(lp * rng.uniform(1.2, 2.0)))
        items.append(out)
    chosen = rng.sample(range(len(items)), sum(KIND_COUNTS.values()))
    kinds = [k for k, n in KIND_COUNTS.items() for _ in range(n)]
    for i, kind in zip(chosen, kinds):
        items[i]["kind"] = kind
    for i in rng.sample(chosen, LOW_GRADE_ITEMS):
        items[i]["low_grade"] = True
    return {"file": f"generated seed {seed} index {index}", "currency": data.get("currency"),
            "sampled": {"seed": seed, "index": index, "resample_prices": resample_prices,
                        "base": str(Path(base).relative_to(ROOT)) if Path(base).is_relative_to(ROOT) else str(base),
                        "cost": [0.5, 0.7], "value": [1.2, 2.0]},
            "items": items}


def write_item_files(dest: Path, count: int, seed: int = 0, resample_prices: bool = False) -> list[Path]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        p = dest / f"items_s{seed}_{i}{'_rp' if resample_prices else ''}.json"
        p.write_text(json.dumps(make_items(seed, i, resample_prices), indent=1), encoding="utf-8")
        paths.append(p.resolve())
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample-prices", action="store_true")
    args = ap.parse_args()
    for p in write_item_files(Path(args.out), args.count, args.seed, args.resample_prices):
        print(p)


if __name__ == "__main__":
    main()
