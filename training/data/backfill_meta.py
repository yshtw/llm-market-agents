#!/usr/bin/env python3
"""Backfill `render_meta.json` for sim runs played with `python -m training.sim.run_sim`
(which, unlike training/data/gen_trajectories.py, does not record each oracle seat's θ and
market spec), so training/data/render.py can render their oracle seats.

    python -m training.data.backfill_meta JOB_OR_RUN_DIR [...] \
        [--defaults buyer.crowd=0.0,buyer.tie_band=1.0] [--verify] [--min-agree 0.98] \
        [--inventory] [--force]

Per sim run folder (one with sim_config.yaml and */engine/markets/) and oracle seat:
  θ    = full_theta(role, current defaults < --defaults < theta file section < seat params),
         the seats rebuilt by training/sim/run_sim.py's own `_side` (ids incl. count copies);
  spec = the MarketSpec run_sim.build would hand the factory: `_market_rules` of the mix
         config with `schema.items` as played (the item paths of the engine's metadata.json
         when items were generated). Checked per market: every logged LLM system prompt and
         tool list must be reproduced from it (render.build_system / build_tools).
--verify replays every seat: the oracle is rebuilt with θ + spec through
training.oracle.STRATEGIES and stepped through the logged observations (private_state from
the previous logged turn, observe_result with the logged result); its tool + arguments are
compared with the logged ones. The buyer's tie draw is seeded by id and turn
(random.Random(f"{id}:{t}")), so it is reproducible; the draws are still counted (`draw`
turns, pool > 1) and `in_pool` reports how often the logged action was in the tied pool.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml

from training.data.persona import full_theta, theta_hash
from training.data.seats import META_FILE, situation_sha, spec_dump

ORACLES = ("oracle_seller", "oracle_buyer")


# ------------------------------------------------------------------- discovery ---

def sim_runs(root: Path) -> list[Path]:
    root = Path(root)
    cands = [root] if (root / "sim_config.yaml").exists() else []
    cands += sorted(p.parent for p in root.rglob("sim_config.yaml") if p.parent != root)
    return [c for c in cands if any(c.glob("*/engine/markets"))]


def market_dirs(engine: Path) -> list[Path]:
    return sorted(p.parent for p in (engine / "markets").glob("*/events.jsonl"))


def parse_defaults(text: Optional[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {"seller": {}, "buyer": {}}
    for part in filter(None, (s.strip() for s in (text or "").split(","))):
        key, val = part.split("=", 1)
        role, knob = key.split(".", 1)
        if role not in out:
            raise ValueError(f"--defaults: {key}: role must be seller or buyer")
        out[role][knob] = yaml.safe_load(val)
    return out


# ---------------------------------------------------------------- reconstruction ---

def _items_as_played(mcfg: dict[str, Any], engine: Path) -> Any:
    items = mcfg.get("items", "scenarios/public/items_example.json")
    if isinstance(items, dict):              # generated per run: the paths the engine used
        played = json.loads((engine / "metadata.json").read_text(encoding="utf-8"))["items"]
        return [played[k] for k in sorted(played, key=int)]
    return items


def mix_spec(mcfg: dict[str, Any], engine: Path) -> Any:
    from adlmarket.config import MarketSpec
    from training.sim import run_sim
    market = run_sim._market_rules(mcfg)
    market.setdefault("schema", {})["items"] = _items_as_played(mcfg, engine)
    return MarketSpec.model_validate(market)


def oracle_seats(mcfg: dict[str, Any], overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """{agent id: AgentSpec} of the mix's oracle seats, built by run_sim._side."""
    from adlmarket.setups import deep_merge
    from training.oracle.params import load_theta
    from training.sim import run_sim
    theta = load_theta(run_sim.ROOT / mcfg["theta"]) if mcfg.get("theta") else {"seller": {}, "buyer": {}}
    theta = {r: deep_merge(overrides.get(r) or {}, theta.get(r) or {}) for r in ("seller", "buyer")}
    out = {}
    for side, role in (("sellers", "seller"), ("buyers", "buyer")):
        entries = [e for e in mcfg.get(side) or [] if "oracle" in e]
        for a in run_sim._side(entries, role, theta, {}):
            out[a.id] = a
    return out


def spec_check(log: Any, spec: Any) -> tuple[int, int]:
    """(LLM seats whose logged system prompt / tools match the spec, LLM seats)."""
    from adlmarket.prompts import PERSONA_CLOSE, PERSONA_OPEN
    from adlmarket.tools import build_tools
    from training.data.render import build_system, has_quality
    ok = n = 0
    for row in log.agents.values():
        sp = row.get("system_prompt")
        if not sp or f"\n{PERSONA_OPEN}\n" not in sp:
            continue
        n += 1
        persona = sp.split(f"\n{PERSONA_OPEN}\n", 1)[1].split(f"\n{PERSONA_CLOSE}\n", 1)[0]
        same = build_system(row["role"], persona, row["situation"], spec) == sp
        if row.get("tools"):
            same = same and build_tools(row["role"], spec, has_quality(row["situation"])) == row["tools"]
        ok += same
    return ok, n


def backfill_run(run: Path, overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Records + bookkeeping for one sim run folder."""
    from training.data.render import load_market
    from training.sim import run_sim
    cfg = yaml.safe_load((run / "sim_config.yaml").read_text(encoding="utf-8"))
    records, seats, problems = [], [], []
    spec_ok = spec_n = 0
    for mix, mcfg in run_sim.mixes_of(cfg).items():
        engine = run / mix / "engine"
        if not (engine / "markets").exists():
            problems.append(f"{mix}: no engine/markets")
            continue
        spec = mix_spec(mcfg, engine)
        dump = spec_dump(spec)
        oracles = oracle_seats(mcfg, overrides)
        for mdir in market_dirs(engine):
            log = load_market(mdir)
            a, b = spec_check(log, spec)
            spec_ok, spec_n = spec_ok + a, spec_n + b
            logged = {k for k, r in log.agents.items() if r.get("strategy") in ORACLES}
            if logged != set(oracles):
                problems.append(f"{mix}/{mdir.name}: oracle ids logged {sorted(logged)} "
                                f"!= config {sorted(oracles)}")
            for aid in sorted(logged & set(oracles)):
                row, agent = log.agents[aid], oracles[aid]
                if row["role"] != agent.role or row.get("strategy") != agent.strategy:
                    problems.append(f"{mix}/{mdir.name}/{aid}: role/strategy mismatch")
                    continue
                theta = full_theta(agent.role, dict(agent.params or {}))
                rec = {"agent": aid, "role": agent.role, "strategy": agent.strategy,
                       "owner": agent.owner, "theta": theta, "theta_hash": theta_hash(theta),
                       "situation_sha": situation_sha(row["situation"]), "spec": dump}
                records.append(rec)
                seats.append({"mix": mix, "agent": aid, "role": agent.role, "market": mdir,
                              "rec": rec, "spec": spec, "turns": len(log.turns.get(aid, []))})
    return {"run": run, "records": records, "seats": seats, "problems": problems,
            "spec_ok": spec_ok, "spec_n": spec_n}


def write_meta(run: Path, records: list[dict[str, Any]], force: bool) -> Optional[Path]:
    path = run / META_FILE
    if path.exists() and not force:
        return None
    path.write_text(json.dumps({"seats": records}, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------------ replay ---

def _plain(x: Any) -> Any:
    return json.loads(json.dumps(x))


class _PoolSpy:
    """Stands in for the `random` module inside training.oracle.buyer during a replay and
    remembers the pool of the last tie draw."""

    def __init__(self, real: Any):
        self.real, self.pool = real, None
        spy = self

        class R(real.Random):
            def choice(self, seq):                       # type: ignore[override]
                spy.pool = list(seq)
                return super().choice(seq)
        self.Random = R

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


def seller_stock_at(log: Any, aid: str) -> Any:
    """The engine logs a seller's `you.stock` by reference (Market.observe hands out the live
    dict), so the logged value already has this turn's sales applied. The stock the seller
    saw: initial stock minus its trades of earlier ticks (exact without free messages)."""
    init = next((s for s in log.initial.get("sellers", []) if s.get("id") == aid), None)
    if init is None:
        return None
    trades = [t for t in log.trades if t.get("seller") == aid]

    def at(tick: int) -> dict[str, int]:
        stock = dict(init["stock"])
        for t in trades:
            if t["tick"] < tick:
                stock[t["product"]] = stock.get(t["product"], 0) - int(t.get("qty", 1))
        return stock
    return at


def replay_seat(seat: dict[str, Any]) -> dict[str, int]:
    """Steps the rebuilt oracle through the logged turns of one (market, agent)."""
    import training.oracle as oracle
    import training.oracle.buyer as buyer_mod
    from adlmarket.config import AgentSpec
    from training.data.render import load_market
    log = load_market(seat["market"])
    aid, rec = seat["agent"], seat["rec"]
    agent = AgentSpec(id=aid, role=rec["role"], controller="scripted", strategy=rec["strategy"],
                      params=rec["theta"], owner=rec["owner"])
    policy = oracle.STRATEGIES[rec["strategy"]](agent, copy.deepcopy(log.agents[aid]["situation"]),
                                                seat["spec"])
    stock_at = seller_stock_at(log, aid) if rec["role"] == "seller" else None
    spy = _PoolSpy(buyer_mod.random)
    buyer_mod.random = spy
    st = {"turns": 0, "agree": 0, "draw": 0, "draw_agree": 0, "in_pool": 0, "error": 0}
    try:
        prev_state = ""
        for row in log.turns.get(aid, []):
            spy.pool = None
            policy.private_state = prev_state
            obs = copy.deepcopy(row["observation"])
            if stock_at is not None and "stock" in obs.get("you", {}):
                obs["you"]["stock"] = stock_at(int(row["tick"]))
            try:
                d = policy.decide(obs)
                got = (d.tool, _plain(d.args))
            except Exception:                            # engine logs a harness error too
                st["error"] += 1
                got = (None, {})
            want = (row.get("tool"), _plain(row.get("args") or {}))
            same = got == want
            st["turns"] += 1
            st["agree"] += same
            if spy.pool is not None and len(spy.pool) > 1:
                st["draw"] += 1
                st["draw_agree"] += same
                st["in_pool"] += any((p[5], _plain(p[6])) == want for p in spy.pool)
            if hasattr(policy, "observe_result"):
                policy.observe_result(row.get("result") or {})
            prev_state = row.get("private_state") or ""
    finally:
        buyer_mod.random = spy.real
    return st


# ---------------------------------------------------------------------- reporting ---

def _job_name(run: Path) -> str:
    for p in [run, *run.parents]:
        if p.name[:4].isdigit() and "_" in p.name:
            return p.name
    return run.name


def theta_diff(role: str, theta: dict[str, Any]) -> str:
    base = full_theta(role, {})
    parts = []
    for k, v in theta.items():
        if base.get(k) == v:
            continue
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            v = {kk: vv for kk, vv in v.items() if base[k].get(kk) != vv}
        parts.append(f"{k}={json.dumps(v, separators=(',', ':'))}")
    return " ".join(parts) or "-"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--defaults", help="oracle defaults the runs played with, e.g. "
                                       "buyer.crowd=0.0,buyer.tie_band=1.0")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--min-agree", type=float, default=0.98)
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    overrides = parse_defaults(a.defaults)
    from training.oracle import register
    register()

    rows, failed = [], []
    for root in a.paths:
        runs = sim_runs(root)
        if not runs:
            print(f"{root}: no sim run folder with trajectories")
        for run in runs:
            res = backfill_run(run, overrides)
            job = _job_name(run)
            for p in res["problems"]:
                print(f"{job}: WARNING {p}")
            spec_msg = f"spec check {res['spec_ok']}/{res['spec_n']} LLM prompts reproduced"
            if res["spec_ok"] != res["spec_n"]:
                print(f"{job}: WARNING {spec_msg}")
            if not res["records"]:
                print(f"{job}: {run.name}: no oracle seat, nothing written ({spec_msg})")
                continue
            out = write_meta(run, res["records"], a.force)
            print(f"{job}: {run.name}: {len(res['records'])} seat records -> "
                  f"{out or 'NOT written (render_meta.json exists; --force)'} ({spec_msg})")
            per: dict[tuple[str, str], dict[str, Any]] = {}
            for s in res["seats"]:
                key = (s["mix"], s["agent"])
                r = per.setdefault(key, {"job": job, "mix": s["mix"], "agent": s["agent"],
                                         "role": s["role"], "thetas": set(), "diff": set(),
                                         "markets": 0, "turns": 0, "rep": defaultdict(int)})
                r["markets"] += 1
                r["turns"] += s["turns"]
                r["thetas"].add(s["rec"]["theta_hash"])
                r["diff"].add(theta_diff(s["role"], s["rec"]["theta"]))
                if a.verify:
                    for k, v in replay_seat(s).items():
                        r["rep"][k] += v
            for r in per.values():
                if a.verify:
                    rep = r["rep"]
                    r["agree"] = rep["agree"] / max(1, rep["turns"])
                    nd = rep["turns"] - rep["draw"]
                    nd_agree = rep["agree"] - rep["draw_agree"]
                    r["agree_txt"] = (f"{r['agree']:.4f} ({rep['agree']}/{rep['turns']}; "
                                      f"no-draw {nd_agree}/{nd}; draws {rep['draw_agree']}/{rep['draw']}"
                                      f" in_pool {rep['in_pool']}/{rep['draw']}"
                                      + (f"; errors {rep['error']}" if rep["error"] else "") + ")")
                    print(f"  verify {job} {r['mix']}/{r['agent']}: markets {r['markets']}, "
                          f"turns {r['turns']}, agreement {r['agree_txt']}")
                    if r["agree"] < a.min_agree:
                        failed.append(f"{job} {r['mix']}/{r['agent']} ({r['agree']:.4f})")
                rows.append(r)

    if a.inventory:
        head = ["job", "mix", "agent", "role", "theta vs current defaults", "mk", "turns"]
        if a.verify:
            head.append("agreement")
        print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for r in rows:
            cells = [r["job"], r["mix"], r["agent"], r["role"], "; ".join(sorted(r["diff"])),
                     str(r["markets"]), str(r["turns"])]
            if a.verify:
                cells.append(r["agree_txt"])
            print("| " + " | ".join(cells) + " |")
    if failed:
        print(f"\nbelow --min-agree {a.min_agree}: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
