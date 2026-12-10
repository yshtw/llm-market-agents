#!/usr/bin/env python3
"""Join multiple rendered / DAgger dataset parts and perform ONE unified group-level train/val split.

    python -m training.data.join_splits PART [PART ...] --out OUT_DIR \
        [--val-frac 0.1] [--seed 0] [--no-dedupe] [--shuffle-val]

Each PART is either a `.jsonl` file or a dataset directory (reading `train.jsonl` and, if present,
`val.jsonl`). All examples are pooled, optionally deduplicated by `render.example_hash`, and split
ONCE on `meta.group` (run + market id without rotation suffix). Because `meta.group` does not depend
on θ or persona, all rotations and all paired persona modes of a market always land on the same side
of the split (zero cross-part or cross-mode leakage).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from training.data import render as R


def _load_part(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    files = [path] if path.is_file() else [
        p for p in (path / "train.jsonl", path / "val.jsonl") if p.is_file()
    ]
    if not files:
        raise FileNotFoundError(f"{path}: no jsonl file(s) found")
    out: list[dict[str, Any]] = []
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    return out


def _split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_role = Counter(e["role"] for e in rows)
    by_tool = Counter(f"{e['role']}:{e['target']['tool_calls'][0]['function']['name']}" for e in rows)
    by_mode = Counter(e.get("meta", {}).get("mode_tag") or "(none)" for e in rows)
    by_source = Counter(e.get("meta", {}).get("source") or "(none)" for e in rows)
    return {
        "examples": len(rows),
        "markets": len({(e["meta"]["group"], e["market"]) for e in rows}),
        "groups": len({e["meta"]["group"] for e in rows}),
        "personas": len({e["meta"]["persona_id"] for e in rows}),
        "by_role": dict(by_role),
        "by_role_tool": dict(sorted(by_tool.items())),
        "by_mode": dict(sorted(by_mode.items())),
        "by_source": dict(sorted(by_source.items())),
    }


def join_datasets(parts: list[Path], out: Path, *, val_frac: float = 0.1, seed: int = 0,
                  dedupe: bool = True, shuffle_val: bool = True) -> dict[str, Any]:
    raw: list[dict[str, Any]] = []
    per_part: dict[str, int] = {}
    for p in parts:
        rows = _load_part(p)
        per_part[str(p)] = len(rows)
        raw.extend(rows)

    dropped = Counter()
    exs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for e in raw:
        if dedupe:
            h = R.example_hash(e)
            if h in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(h)
        exs.append(e)

    roles: dict[str, set[str]] = defaultdict(set)
    for e in exs:
        roles[e["meta"]["group"]].add(e["role"])
    strata = {g: "+".join(sorted(rs)) for g, rs in roles.items()}
    val_groups = R.split_by_group([e["meta"]["group"] for e in exs], val_frac, seed, strata)

    train = [e for e in exs if e["meta"]["group"] not in val_groups]
    val = [e for e in exs if e["meta"]["group"] in val_groups]

    random.Random(seed).shuffle(train)
    if shuffle_val:
        random.Random(seed + 1).shuffle(val)

    # Sanity check: zero group overlap
    train_groups = {e["meta"]["group"] for e in train}
    assert not (train_groups & val_groups), "group leakage between train and val"

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    st = {
        "parts": per_part,
        "raw_total": len(raw),
        "dropped": dict(dropped),
        "val_frac": val_frac,
        "seed": seed,
        "val_groups": sorted(val_groups),
        "train": _split_summary(train),
        "val": _split_summary(val),
    }
    (out / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    return st


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--no-shuffle-val", action="store_true")
    a = ap.parse_args(argv)
    st = join_datasets(a.parts, a.out, val_frac=a.val_frac, seed=a.seed,
                       dedupe=not a.no_dedupe, shuffle_val=not a.no_shuffle_val)
    print(json.dumps({k: st[k] for k in ("train", "val", "dropped")}, indent=1, ensure_ascii=False))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
