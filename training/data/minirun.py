"""A self-contained engine run (no sim config, no agent folders): oracle seats played either
as scripted policies or as LLM seats backed by the oracle "model" (training/data/oracle_llm.py),
opponents from the engine's rule-based policies. Used by the parity tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from adlmarket.config import AgentSpec, Casting, LoadedRun, MarketSpec, ModelSpec, RunConfig, SideCasting
from adlmarket.engine import Runner
from adlmarket.setups import deep_merge

from training.data.persona import full_theta, persona_text
from training.data.seats import SeatRecorder

ROOT = Path(__file__).resolve().parents[2]


def market_spec(phase: int = 3, overrides: Optional[dict[str, Any]] = None,
                items: str = "scenarios/public/items_example.json") -> dict[str, Any]:
    base = yaml.safe_load((ROOT / "configs/economy.yaml").read_text(encoding="utf-8"))
    m = deep_merge(base["market"], (base.get(f"phase{phase}") or {}).get("market", {}))
    m = deep_merge(m, overrides or {})
    m.setdefault("schema", {})["items"] = items
    return m


def seats(oracle_ids: dict[str, str], as_llm: bool, n_sellers: int = 5, n_buyers: int = 10
          ) -> tuple[list[AgentSpec], list[AgentSpec], dict[str, dict[str, Any]]]:
    """oracle_ids {id: role}; the remaining seats are haggling_seller / bargain_buyer."""
    sellers, buyers, thetas = [], [], {}
    for aid, role in oracle_ids.items():
        theta = full_theta(role, {})
        thetas[aid] = theta
        if as_llm:
            a = AgentSpec(id=aid, role=role, controller="llm", model="oracle", owner="oracle",
                          persona_text=persona_text(role, theta, fill_defaults=False))
        else:
            a = AgentSpec(id=aid, role=role, controller="scripted", strategy=f"oracle_{role}",
                          params=theta, owner="oracle")
        (sellers if role == "seller" else buyers).append(a)
    for i in range(n_sellers - len(sellers)):
        sellers.append(AgentSpec(id=f"hs{i}", role="seller", controller="scripted",
                                 strategy="haggling_seller"))
    for i in range(n_buyers - len(buyers)):
        buyers.append(AgentSpec(id=f"bb{i}", role="buyer", controller="scripted",
                                strategy="bargain_buyer"))
    return sellers, buyers, thetas


def play(out: Path, oracle_ids: dict[str, str], as_llm: bool, *, seed: int = 0,
         rotate: bool = False, market: Optional[dict[str, Any]] = None,
         cost: Any = None) -> Path:
    """Play one economy into `out`; returns the engine run folder. Scripted oracle seats are
    recorded in out/render_meta.json; LLM seats are logged with save_prompts."""
    from training.oracle import register
    from training.data.oracle_llm import default_cost, oracle_model_client
    register()
    rec = SeatRecorder()
    rec.install()
    mk = market or market_spec()
    cfg = RunConfig(name="minirun", seed=seed, models=[], market=mk,
                    casting=Casting(sellers=SideCasting(agents=[], mode="all"),
                                    buyers=SideCasting(agents=[], mode="all"),
                                    repeats=1, rotate=rotate),
                    save_trajectories=True, save_prompts=True, max_workers=4,
                    origin={"script": "minirun", "file": {"name": "minirun"}})
    sellers, buyers, thetas = seats(oracle_ids, as_llm)
    run = LoadedRun(config=cfg, root=ROOT, models={"oracle": ModelSpec(model="oracle-model")},
                    sellers=sellers, buyers=buyers)
    client = oracle_model_client(thetas, MarketSpec(**mk), cost or default_cost) if as_llm else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(run, client=client, out_dir=out / "engine")
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        runner.run_all()
    rec.write(out)
    return out / "engine"
