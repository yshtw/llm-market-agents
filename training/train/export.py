#!/usr/bin/env python3
"""Copy a trained adapter into an agent folder and run the final checks on it.

    python -m training.train.export ADAPTER_DIR --agent <id> --role seller [--persona p.md ...]
    python -m training.train.export ADAPTER_DIR --check-only

Copies adapter_config.json + adapter_model.safetensors into agents/<id>/<role>/checkpoint/
(optionally persona files as persona_1.md ...), then runs the same structural checks as
scripts/check_submission.py (`check_lora`, imported from that file) and the harness's own
adapter check (adlmarket.config.check_adapter, with the base model's `lora_rename` from
configs/models.yaml). Exit status 1 on any error.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FILES = ("adapter_config.json", "adapter_model.safetensors")


def _check_submission_module():
    spec = importlib.util.spec_from_file_location("check_submission", ROOT / "scripts/check_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                        # type: ignore[union-attr]
    return mod


def check(ck: Path, role: str = "seller") -> tuple[list[str], list[str]]:
    """(errors, warnings) for one checkpoint folder."""
    cs = _check_submission_module()
    rep = cs.Report()
    cs.check_lora(ck, role, rep)
    errors, warnings = list(rep.errors), list(rep.warnings)
    from adlmarket.config import MAX_LORA_RANK, check_adapter
    models = yaml.safe_load((ROOT / "configs/models.yaml").read_text(encoding="utf-8"))["models"]
    base = models.get("base", {})
    try:
        check_adapter("export", ck, base.get("model", "Qwen/Qwen3.5-4B"), base.get("lora_rename") or {},
                      max_rank=MAX_LORA_RANK)
    except ValueError as exc:
        errors.append(f"harness: {exc}")
    return errors, warnings


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--agent", help="agents/<agent>/<role>/checkpoint is the destination")
    ap.add_argument("--role", choices=("seller", "buyer"))
    ap.add_argument("--persona", action="append", default=[], type=Path)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing checkpoint")
    a = ap.parse_args(argv)
    for f in FILES:
        if not (a.adapter / f).is_file():
            print(f"ERROR: {a.adapter / f} missing")
            return 1
    ck = a.adapter
    if not a.check_only:
        if not (a.agent and a.role):
            ap.error("--agent and --role are required unless --check-only")
        if a.agent in ("_ta", "example_student"):
            ap.error("refusing to write into a reference agent folder")
        dest = ROOT / "agents" / a.agent / a.role
        ck = dest / "checkpoint"
        if ck.exists() and any(ck.iterdir()) and not a.force:
            print(f"ERROR: {ck} is not empty (use --force)")
            return 1
        ck.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copy2(a.adapter / f, ck / f)
        for i, p in enumerate(a.persona, 1):
            shutil.copy2(p, dest / f"persona_{i}.md")
        print(f"copied adapter to {ck}")
    errors, warnings = check(ck, a.role or "seller")
    for w in warnings:
        print(f"  warning: {w}")
    for e in errors:
        print(f"  ERROR: {e}")
    print("OK: adapter passes the final checks" if not errors else f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
