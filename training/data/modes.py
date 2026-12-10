#!/usr/bin/env python3
"""Single-source-of-truth CLI for paired multi-mode persona generation and dataset building.

Reads a YAML spec defining a role, its persona modes (each with a salient `STRATEGY MODE` tag
and oracle θ), and DAgger trajectory sources:

    role: buyer
    modes:
      - name: race_crowd
        tag: RACE_CROWD
        theta: {expect_frac: 1.0, crowd: 0.5, p_low: 0.05, tie_band: 0.0, haggle: false, ...}
    sources:
      - name: p3_student
        agents: [final_buyer_p1, _v4_buyer_p1]
        cap: 12
        jobs: [130, 132, 133]

Subcommands:
  write-personas   Write persona_1.md .. persona_K.md using persona.persona_text (byte-for-byte
                   identical to the training prompts).
  check-personas   Verify existing persona_*.md files match persona.persona_text exactly.
  build-dataset    Relabel every (source, mode) with val_frac=0 and identical sampling seed so
                   all modes share the exact same (market, agent, turn) states, then run ONE
                   unified group-level train/val split via join_splits (zero leakage) and report
                   cross-mode counterfactual label divergence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data import dagger as D  # noqa: E402
from training.data import join_splits as JS  # noqa: E402
from training.data import persona as P  # noqa: E402


def load_spec(path: Path) -> dict[str, Any]:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("role") not in ("seller", "buyer"):
        raise ValueError(f"{path}: spec must define role: seller | buyer")
    modes = spec.get("modes") or []
    if not modes:
        raise ValueError(f"{path}: spec must define non-empty modes list")
    tags = [m["tag"].strip() for m in modes]
    if len(set(tags)) != len(tags) or any(not t for t in tags):
        raise ValueError(f"{path}: mode tags must be non-empty and unique: {tags}")
    names = [m["name"].strip() for m in modes]
    if len(set(names)) != len(names) or any(not n for n in names):
        raise ValueError(f"{path}: mode names must be non-empty and unique: {names}")
    return spec


def render_personas(spec: dict[str, Any]) -> list[tuple[str, str]]:
    """Return [(mode_tag, persona_text), ...] in spec order."""
    role = spec["role"]
    return [(m["tag"].strip(), P.persona_text(role, m.get("theta"), mode_tag=m["tag"].strip()))
            for m in spec["modes"]]


def write_personas(spec: dict[str, Any], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for i, (_, text) in enumerate(render_personas(spec), 1):
        p = out_dir / f"persona_{i}.md"
        p.write_text(text + "\n", encoding="utf-8")
        written.append(p)
    return written


def check_personas(spec: dict[str, Any], agent_dir: Path) -> list[str]:
    """Return list of mismatch errors (empty means exact match)."""
    agent_dir = Path(agent_dir)
    errs: list[str] = []
    for i, (tag, expected) in enumerate(render_personas(spec), 1):
        p = agent_dir / f"persona_{i}.md"
        if not p.is_file():
            errs.append(f"{p}: missing (expected mode {tag})")
            continue
        actual = p.read_text(encoding="utf-8").strip()
        if actual != expected.strip():
            errs.append(f"{p}: content mismatch for mode {tag} "
                        f"(expected pid={P.persona_id(expected)}, got pid={P.persona_id(actual)})")
    return errs


def resolve_job_dirs(jobs_root: Path, job_ids: list[int | str]) -> list[Path]:
    jobs_root = Path(jobs_root)
    out: list[Path] = []
    for j in job_ids:
        if isinstance(j, str) and (Path(j).is_dir() or (jobs_root / j).is_dir()):
            out.append(Path(j) if Path(j).is_dir() else (jobs_root / j))
            continue
        prefix = f"{int(j):04d}_*"
        matches = sorted(p for p in jobs_root.glob(prefix) if p.is_dir())
        if not matches:
            raise FileNotFoundError(f"no job directory matching {jobs_root / prefix}")
        out.append(matches[0])
    return out


def _action_key(ex: dict[str, Any]) -> tuple[str, str]:
    fn = ex["target"]["tool_calls"][0]["function"]
    args = {k: v for k, v in json.loads(fn["arguments"]).items() if k != "private_state"}
    return fn["name"], json.dumps(args, sort_keys=True, ensure_ascii=False)


def counterfactual_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure pairing completeness and cross-mode label divergence over (id -> mode -> action)."""
    by_state: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for ex in rows:
        tag = (ex.get("meta") or {}).get("mode_tag") or "(none)"
        by_state[ex["id"]][tag] = _action_key(ex)
    modes = sorted({m for d in by_state.values() for m in d})
    full_states = [d for d in by_state.values() if len(d) == len(modes)]
    any_diff = sum(len(set(d.values())) > 1 for d in full_states)
    pair_diff: dict[str, dict[str, Any]] = {}
    for a, b in combinations(modes, 2):
        shared = [d for d in by_state.values() if a in d and b in d]
        diff = sum(d[a] != d[b] for d in shared)
        tool_diff = sum(d[a][0] != d[b][0] for d in shared)
        pair_diff[f"{a} vs {b}"] = {
            "shared": len(shared),
            "action_diff": diff,
            "action_diff_pct": round(100 * diff / len(shared), 1) if shared else 0.0,
            "tool_diff": tool_diff,
            "tool_diff_pct": round(100 * tool_diff / len(shared), 1) if shared else 0.0,
        }
    return {
        "modes": modes,
        "unique_states": len(by_state),
        "fully_paired_states": len(full_states),
        "fully_paired_pct": round(100 * len(full_states) / len(by_state), 1) if by_state else 0.0,
        "any_mode_diff_states": any_diff,
        "any_mode_diff_pct": round(100 * any_diff / len(full_states), 1) if full_states else 0.0,
        "pairwise": pair_diff,
    }


def build_paired_dataset(spec: dict[str, Any], *, jobs_root: Path, out: Path,
                         parts_dir: Optional[Path] = None,
                         tokenizer: Optional[str] = "Qwen/Qwen3.5-4B",
                         max_tokens: Optional[int] = 32768,
                         val_frac: float = 0.1, seed: int = 0,
                         state_mode: str = "student",
                         log=print) -> dict[str, Any]:
    from training.oracle import register
    register()
    role = spec["role"]
    sources = spec.get("sources") or []
    if not sources:
        raise ValueError("spec must define non-empty sources list for build-dataset")
    out = Path(out)
    pdir = Path(parts_dir) if parts_dir else (out.parent / "parts" / out.name)
    pdir.mkdir(parents=True, exist_ok=True)

    part_paths: list[Path] = []
    for src in sources:
        sname = src["name"]
        agents = set(src["agents"]) if isinstance(src["agents"], list) else {
            x.strip() for x in str(src["agents"]).split(",") if x.strip()
        }
        cap = src.get("cap")
        paths = resolve_job_dirs(jobs_root, src["jobs"])
        src_seed = int(src.get("seed", seed))
        for m in spec["modes"]:
            mname, tag, theta = m["name"], m["tag"].strip(), m.get("theta")
            dest = pdir / f"{sname}__{mname}"
            log(f"[build] source={sname} mode={mname} ({tag}) jobs={len(paths)} cap={cap}")
            D.build(paths, agents, role, dest, theta=theta, state_mode=state_mode,
                    max_per_market=cap, val_frac=0.0, tokenizer=tokenizer,
                    max_tokens=max_tokens, seed=src_seed, mode_tag=tag, log=log)
            part_paths.append(dest)

    st = JS.join_datasets(part_paths, out, val_frac=val_frac, seed=seed, dedupe=True, shuffle_val=True)
    # Compute counterfactual pairing & divergence statistics on train and val
    for split in ("train", "val"):
        rows = [json.loads(line) for line in (out / f"{split}.jsonl").open(encoding="utf-8") if line.strip()]
        cf = counterfactual_stats(rows)
        st[split]["counterfactual"] = cf
        for pair, info in cf["pairwise"].items():
            if info["shared"] > 0 and info["action_diff"] == 0:
                log(f"WARNING [{split}]: {pair} has 0/{info['shared']} action divergence (redundant modes!)")
    st["spec"] = {"role": role, "modes": spec["modes"], "sources": sources}
    (out / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    return st


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_wr = sub.add_parser("write-personas", help="Write persona_1..K.md from spec")
    p_wr.add_argument("--config", type=Path, required=True)
    p_wr.add_argument("--out-dir", type=Path, required=True)

    p_ck = sub.add_parser("check-personas", help="Verify persona_1..K.md match spec byte-for-byte")
    p_ck.add_argument("--config", type=Path, required=True)
    p_ck.add_argument("--agent-dir", type=Path, required=True)

    p_bd = sub.add_parser("build-dataset", help="Build paired multi-mode DAgger dataset with unified val split")
    p_bd.add_argument("--config", type=Path, required=True)
    p_bd.add_argument("--out", type=Path, required=True)
    p_bd.add_argument("--jobs-dir", type=Path, default=Path.home() / "bazaar_runs/jobs")
    p_bd.add_argument("--parts-dir", type=Path)
    p_bd.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    p_bd.add_argument("--no-tokenizer", action="store_true")
    p_bd.add_argument("--max-tokens", type=int, default=32768)
    p_bd.add_argument("--val-frac", type=float, default=0.1)
    p_bd.add_argument("--seed", type=int, default=0)
    p_bd.add_argument("--state", choices=["student", "shadow"], default="student")

    a = ap.parse_args(argv)
    spec = load_spec(a.config)

    if a.cmd == "write-personas":
        written = write_personas(spec, a.out_dir)
        for p in written:
            print(f"wrote {p} ({p.stat().st_size} bytes)")
        return 0

    if a.cmd == "check-personas":
        errs = check_personas(spec, a.agent_dir)
        if errs:
            for e in errs:
                print(f"ERROR: {e}")
            return 1
        print(f"OK: all {len(spec['modes'])} personas match {a.config}")
        return 0

    if a.cmd == "build-dataset":
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        st = build_paired_dataset(
            spec, jobs_root=a.jobs_dir, out=a.out, parts_dir=a.parts_dir,
            tokenizer=None if a.no_tokenizer else a.tokenizer,
            max_tokens=a.max_tokens, val_frac=a.val_frac, seed=a.seed, state_mode=a.state,
        )
        print(json.dumps({
            "train": st["train"], "val": st["val"], "dropped": st["dropped"],
        }, indent=1, ensure_ascii=False))
        print(f"BUILD_DONE {a.out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
