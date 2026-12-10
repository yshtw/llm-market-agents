"""training/data/backfill_meta.py rebuilds exactly the render_meta.json that
training/data/gen_trajectories.py records, and its replay reproduces the logged oracle actions.

    python3 -m pytest training/tests/test_backfill_meta.py -q     (or run as a plain script)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data import backfill_meta as B  # noqa: E402
from training.data.seats import META_FILE  # noqa: E402


def _generate(config: str, out: Path) -> list[dict]:
    from training.data.gen_trajectories import generate
    from training.sim import run_sim
    cfg = run_sim.load_config(ROOT / "training/configs" / config)
    cfg["seeds"] = 1
    generate(cfg, out)
    recorded = json.loads((out / META_FILE).read_text(encoding="utf-8"))["seats"]
    (out / META_FILE).unlink()
    return recorded


def _check(config: str, tmp: Path, role: str) -> None:
    from training.oracle import register
    register()
    run = tmp / config.replace(".yaml", "")
    recorded = _generate(config, run)
    assert B.sim_runs(tmp) == [run]
    res = B.backfill_run(run, B.parse_defaults(None))
    assert not res["problems"], res["problems"]
    assert B.write_meta(run, res["records"], force=False) is not None
    assert B.write_meta(run, res["records"], force=False) is None          # no overwrite
    backfilled = json.loads((run / META_FILE).read_text(encoding="utf-8"))["seats"]
    key = lambda r: (r["agent"], r["situation_sha"])                      # noqa: E731
    want = {key(r): r for r in recorded}
    got = {key(r): r for r in backfilled}
    assert want and got.keys() == want.keys()
    for k, r in want.items():
        for f in ("theta", "theta_hash", "situation_sha", "spec", "role", "strategy", "owner"):
            assert got[k][f] == r[f], (k, f)
    seats = [s for s in res["seats"] if s["role"] == role]
    assert seats
    for s in seats:
        st = B.replay_seat(s)
        assert st["turns"] > 0 and st["agree"] == st["turns"], (s["market"].name, st)


def test_backfill_seller(tmp_path: Path) -> None:
    _check("data_smoke_p1.yaml", tmp_path, "seller")


def test_backfill_buyer(tmp_path: Path) -> None:
    _check("data_smoke_p2.yaml", tmp_path, "buyer")


if __name__ == "__main__":
    for fn in (test_backfill_seller, test_backfill_buyer):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))
        print(f"{fn.__name__}: ok")
