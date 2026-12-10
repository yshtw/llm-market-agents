#!/usr/bin/env python3
"""Play markets with any mix of oracle, engine rule-based and LLM agents, unmodified engine.

    python -m training.sim.run_sim --config training/configs/sim_phase1_mock.yaml
    python -m training.sim.run_sim --config training/configs/sim_phase2_mock.yaml --out runs/p2

A sim config (YAML, see training/configs/) lists the exact seats of one market shape
(`sellers`, `buyers`), or several shapes as a league (`mixes: {name: {sellers, buyers}}`);
each is played `seeds` times (one economy per seed, each with its own item file) and,
like graded markets, once per seller seat with the stock rotated. Seat entries:

    {oracle: seller | buyer, id: ..., params: {...}}  an oracle; θ = `theta` file + params
    {scripted: <engine strategy>, id: ..., params: {...}, owner: ta}
                                                       an adlmarket.policies.SCRIPTED policy
    {agent: <path / glob>, personas: [...], lora: ...} an engine agent entry, as in
                                                       configs/market.yaml (LLM agents)
    any entry may add `count: n` (persona copies cycled, ids <id>_2, <id>_3, ... as the
    engine's casting names them) and `owner:`.

Agents with owner `ta` are the grade anchors of the graded role (`phase` 1: sellers,
2: buyers; 3: both roles ranked, no grade line): the phase grade formula of adlmarket.report
is applied per mix, and every agent also gets `ratio` = raw / median same-role reference raw over
the whole run (training/sim/analysis.py). Output folder: per mix the engine's run files
(<mix>/engine/: scores, transcripts, final books), plus sim_config.yaml, sim_summary.json
and sim_summary.md.
With `mock_llm: false` LLM agents call the vLLM server of configs/models.yaml, which must
be running; their LoRAs are registered as the engine's own scripts do.
With `standins: true` (and `mock_llm: true`) LLM seats with a profile in
training/configs/standins.yaml play the fitted ref_seller / ref_buyer stand-ins instead.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import yaml

from adlmarket.config import (AgentSpec, Casting, GradingSpec, LoadedRun, RunConfig, SideCasting,
                              check_credentials, expand_agents, resolve_run)
from adlmarket.engine import Runner
from adlmarket.setups import deep_merge

from training.oracle import register
from training.oracle.params import buyer_params, load_theta, seller_params
from training.sim import analysis
from training.sim.make_items import write_item_files
from training.sim import standins as ref_standins
from training.sim import adversaries

ROOT = Path(__file__).resolve().parents[2]
PHASE_ROLES = {1: ("seller",), 2: ("buyer",), 3: ("seller", "buyer")}
PHASE_SECTION = {1: "phase1", 2: "phase2", 3: "phase3"}
PERSONAS = 3                     # personas_per_student in graded runs (agent ids <id>_p1..)


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg.setdefault("name", Path(path).stem)
    return cfg


def _market_rules(cfg: dict[str, Any]) -> dict[str, Any]:
    """The base config's `market` with its phase section and the sim's overrides on top."""
    base = yaml.safe_load((ROOT / cfg.get("base_config", "configs/economy.yaml")).read_text(encoding="utf-8"))
    market = deep_merge(base.get("market", {}), (base.get(PHASE_SECTION[cfg["phase"]]) or {}).get("market", {}))
    return deep_merge(market, cfg.get("market") or {})


def _copies(agents: list[AgentSpec], count: Optional[int], owner: Optional[str]) -> list[AgentSpec]:
    """`count` seats cycling through `agents`; repeats get the casting's copy ids <id>_2 ..."""
    n = count or len(agents)
    out = []
    for k in range(n):
        a = agents[k % len(agents)]
        copy_no = k // len(agents)
        upd: dict[str, Any] = {}
        if copy_no:
            upd["id"] = f"{a.id}_{copy_no + 1}"
        if owner:
            upd["owner"] = owner
        out.append(a.model_copy(update=upd) if upd else a)
    return out


def _side(entries: list[dict[str, Any]], role: str, theta: dict[str, dict[str, Any]],
          resolved: dict[str, AgentSpec]) -> list[AgentSpec]:
    seats: list[AgentSpec] = []
    for e in entries:
        e = dict(e)
        count, owner = e.pop("count", None), e.pop("owner", None)
        if "oracle" in e:
            if e["oracle"] != role:
                raise ValueError(f"oracle entry {e} sits on the {role} side")
            params = deep_merge(theta[role], e.get("params") or {})
            (seller_params if role == "seller" else buyer_params)(params)        # validate
            base = AgentSpec(id=e.get("id", f"oracle_{role}"), role=role, controller="scripted",
                             strategy=f"oracle_{role}", params=params, owner=owner or "oracle")
            seats += _copies([base], count, None)
        elif "scripted" in e:
            base = AgentSpec(id=e.get("id", e["scripted"]), role=role, controller="scripted",
                             strategy=e["scripted"], params=e.get("params") or {},
                             owner=owner or "ta")
            seats += _copies([base], count, None)
        elif "agent" in e:
            ids = [a.id for a in expand_agents([e], ROOT, PERSONAS)]
            seats += _copies([resolved[i] for i in ids], count, owner)
        else:
            raise ValueError(f"seat entry needs oracle / scripted / agent: {e}")
    ids = [a.id for a in seats]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{role} ids used twice: {dupes} (give entries distinct `id`s)")
    return seats


def build(cfg: dict[str, Any], out: Path) -> LoadedRun:
    """The engine run for one mix (`sellers` / `buyers` seat lists): seats resolved, items in place."""
    if cfg.get("phase") not in PHASE_ROLES:
        raise ValueError("phase must be 1 (sellers graded), 2 (buyers graded) or 3 (both ranked)")
    seeds = int(cfg.get("seeds", 1))
    items = cfg.get("items", "scenarios/public/items_example.json")
    if isinstance(items, dict):                # {generate: {...}}: fresh files per economy
        items = [str(p) for p in write_item_files(out / "items", seeds, **items["generate"])]
    if isinstance(items, list) and len(items) != seeds:
        raise ValueError(f"items lists {len(items)} files for {seeds} seeds")
    market = _market_rules(cfg)
    market.setdefault("schema", {})["items"] = items
    engine_entries = {side: [{k: v for k, v in e.items() if k not in ("count", "owner")}
                             for e in cfg[side] if "agent" in e] for side in ("sellers", "buyers")}
    run_cfg = RunConfig(
        name=cfg["name"], seed=int(cfg.get("seed", 0)), models=cfg.get("models", ["configs/models.yaml"]),
        market=market,
        casting=Casting(sellers=SideCasting(agents=engine_entries["sellers"], mode="all"),
                        buyers=SideCasting(agents=engine_entries["buyers"], mode="all"),
                        repeats=seeds, rotate=True),
        personas_per_student=PERSONAS,
        save_trajectories=bool(cfg.get("save_trajectories", False)),
        save_prompts=bool(cfg.get("save_prompts", False)),
        max_workers=int(cfg.get("max_workers", 8)),
        parallel_markets=int(cfg.get("parallel_markets", 1)),
        call_timeout=float(cfg.get("call_timeout", 120.0)),
        call_retries=int(cfg.get("call_retries", 4)),
        origin={"script": "training/sim/run_sim.py", "file": cfg})
    run = resolve_run(run_cfg, ROOT)
    resolved = {a.id: a for a in run.sellers + run.buyers}
    theta = load_theta(ROOT / cfg["theta"]) if cfg.get("theta") else {"seller": {}, "buyer": {}}
    run.sellers = _side(cfg["sellers"], "seller", theta, resolved)
    run.buyers = _side(cfg["buyers"], "buyer", theta, resolved)
    if cfg.get("standins") and cfg.get("mock_llm", True):
        profiles = ref_standins.load_profiles()
        run.sellers = use_standins(run.sellers, profiles)
        run.buyers = use_standins(run.buyers, profiles)
    return run


def use_standins(seats: list[AgentSpec], profiles: dict[str, Any]) -> list[AgentSpec]:
    """LLM seats with a fitted profile -> scripted ref_seller / ref_buyer (same id, owner)."""
    out = []
    for a in seats:
        name = ref_standins.persona(a.id)
        if a.controller == "llm" and name in profiles:
            a = a.model_copy(update={"controller": "scripted", "strategy": f"ref_{a.role}",
                                     "params": {"profile": name}})
        out.append(a)
    return out


def mixes_of(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{mix name: full single-mix config}. A config either lists `sellers` / `buyers` (one
    mix, "main") or `mixes: {name: {sellers, buyers, market?}}` (a league: each mix played
    with the same seeds; a mix's `market` is merged over the config's)."""
    if "mixes" not in cfg:
        return {"main": cfg}
    base = {k: v for k, v in cfg.items() if k != "mixes"}
    out = {}
    for name, mix in cfg["mixes"].items():
        unknown = set(mix) - {"sellers", "buyers", "market"}
        if unknown:
            raise ValueError(f"mix {name}: unknown keys {sorted(unknown)}")
        out[name] = {**base, "name": f"{cfg['name']}_{name}", "sellers": mix["sellers"],
                     "buyers": mix["buyers"],
                     "market": deep_merge(base.get("market") or {}, mix.get("market") or {})}
    return out


def run_sim(cfg: dict[str, Any], out: Path, quiet: bool = False) -> dict[str, Any]:
    """Play every mix of the sim config into `out/<mix>/engine`; returns the summary
    {mixes: {name: per-mix summary}, league: ..., checks_ok, ...} (also written to
    out/sim_summary.json and .md)."""
    register()
    ref_standins.register()
    adversaries.register()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")
    roles = PHASE_ROLES[cfg["phase"]]
    grading = GradingSpec(**cfg.get("grading", {})) if cfg["phase"] in (1, 2) else None
    mock = bool(cfg.get("mock_llm", True))
    started = time.time()
    per_mix = {}
    for name, mcfg in mixes_of(cfg).items():
        mdir = out / name
        run = build(mcfg, mdir)
        runner = Runner(run, mock_llm=mock, out_dir=mdir / "engine",
                        invocation=" ".join(["python", *sys.argv]))
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                _play(runner, run, mock)
        else:
            _play(runner, run, mock)
        per_mix[name] = analysis.summarize(mdir / "engine", roles, grading)
    league = analysis.league(per_mix, roles)
    summary = {"name": cfg["name"], "phase": cfg["phase"], "mock_llm": mock,
               "seconds": round(time.time() - started, 1), "checks_ok": league["checks_ok"],
               "league": league, "mixes": per_mix}
    (out / "sim_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "sim_summary.md").write_text(analysis.to_markdown(summary, cfg["name"]), encoding="utf-8")
    return summary


def _play(runner: Runner, run: LoadedRun, mock: bool) -> None:
    if not mock and any(a.controller == "llm" for a in run.everyone()):
        from adlmarket.serving import register_adapters
        check_credentials(run)
        register_adapters(run)
    runner.run_all()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="output folder (default <output_dir>/<name>_<time>)")
    ap.add_argument("--seeds", type=int, help="override the config's number of seeds")
    ap.add_argument("--random-items", type=int, metavar="SEED",
                    help="play freshly generated item files (training/sim/make_items.py) instead")
    ap.add_argument("--resample-prices", action="store_true",
                    help="with --random-items: also redraw every cost and value")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.random_items is not None:
        cfg["items"] = {"generate": {"seed": args.random_items, "resample_prices": args.resample_prices}}
        cfg["name"] += f"_items{args.random_items}{'rp' if args.resample_prices else ''}"
    out = Path(args.out) if args.out else \
        ROOT / cfg.get("output_dir", "training/runs") / f"{cfg['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    summary = run_sim(copy.deepcopy(cfg), out)
    print((out / "sim_summary.md").read_text(encoding="utf-8"))
    print(f"wrote {out}")
    return 0 if summary["checks_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
