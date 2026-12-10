#!/usr/bin/env python3
"""DAgger relabel: live sim runs where a (student) LLM seat played -> SFT examples whose
context is exactly what that seat saw (its own history, actions, results, private_state)
and whose target is what the oracle would have done in that state.

    python -m training.data.dagger JOB_OR_RUN_DIR [...] --agents _v0_seller_p1[,..] \
        --role seller --out training/data/datasets/NAME [--theta-json '{...}'] \
        [--state student|shadow] [--max-per-market N] [--val-frac 0.1] \
        [--tokenizer Qwen/Qwen3.5-4B] [--max-tokens 32768] [--seed 0]

Per sim run (backfill_meta.sim_runs), mix (spec = backfill_meta.mix_spec) and market, each
selected seat is replayed with render.simulate_seat; its system prompt gets the persona of
the θ played (persona_text(role, θ); default θ when --theta-json is not given) and is
checked against a fresh build_system / build_tools (`spec_check` in stats).
At every decision turn the oracle (training.oracle.STRATEGIES, params = full_theta(role, θ))
decides on the observation as shown with private_state =
  * --state student (default): the seat's own current private_state; when it does not
    decode (non-empty, no `k=v`) or decide raises, the shadow state (`fallback`);
  * --state shadow: the oracle's own state carried from its previous relabel decision.
observe_result (if the oracle has one) gets the logged result of the seat's actual action.
The target is the oracle call (`private_state` = its new state, args normalized as render
does for scripted seats); the history keeps the seat's logged calls.

Writes train.jsonl / val.jsonl (render's schema, split by market group) and stats.json.
Extra meta per example: source "dagger", agree (oracle tool+args == logged, ignoring
private_state), student_tool, student_args, fallback, label_state ("student" | "shadow"),
and for sellers student_below_cost / oracle_below_cost (price < unit cost of the grade).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import yaml

from training.data import render as R
from training.data.backfill_meta import market_dirs, mix_spec, sim_runs
from training.data.persona import full_theta, persona_id, persona_text, theta_hash

PRICE_TOOLS = ("set_price", "make_offer")


def _plain(x: Any) -> Any:
    return json.loads(json.dumps(x))


def _strip_state(args: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in _plain(args or {}).items() if k != "private_state"}


def below_cost(tool: Optional[str], args: dict[str, Any], sit: dict[str, Any]) -> Optional[bool]:
    """Seller price action priced under the unit cost of its grade (None: not a price action)."""
    if tool not in PRICE_TOOLS or "price" not in args:
        return None
    pid = args.get("product_id")
    costs = sit.get("your_low_grade_unit_cost") if args.get("grade") == "low" else None
    cost = (costs or {}).get(pid, (sit.get("your_unit_cost") or {}).get(pid))
    try:
        return cost is not None and float(args["price"]) < float(cost)
    except (TypeError, ValueError):
        return None


class OracleLabeler:
    """The relabel callback for render.simulate_seat; keeps per-turn bookkeeping."""

    def __init__(self, aid: str, role: str, theta: dict[str, Any], sit: dict[str, Any],
                 spec: Any, state_mode: str = "student"):
        import training.oracle as oracle
        from adlmarket.config import AgentSpec
        from training.oracle.common import decode
        strategy = f"oracle_{role}"
        agent = AgentSpec(id=aid, role=role, controller="scripted", strategy=strategy,
                          params=theta, owner="oracle")
        self.policy = oracle.STRATEGIES[strategy](agent, copy.deepcopy(sit), spec)
        self.decode, self.mode, self.shadow = decode, state_mode, ""
        self.log: list[dict[str, Any]] = []

    def _decide(self, obs: dict[str, Any], state: str) -> Any:
        self.policy.private_state = state
        return self.policy.decide(copy.deepcopy(obs))

    def __call__(self, row: dict[str, Any], obs: dict[str, Any], state: str):
        info = {"tick": row["tick"], "fallback": False, "error": None, "used": self.mode}
        d = None
        if self.mode == "student":
            if state and not self.decode(state):
                info["fallback"], info["error"] = True, "undecodable"
            else:
                try:
                    d = self._decide(obs, state)
                except Exception as e:                   # noqa: BLE001
                    info["fallback"], info["error"] = True, f"{type(e).__name__}: {e}"[:200]
            if d is None:
                info["used"] = "shadow"
        if d is None:
            try:
                d = self._decide(obs, self.shadow)
            except Exception as e:                       # noqa: BLE001
                info["error"] = f"shadow {type(e).__name__}: {e}"[:200]
        if hasattr(self.policy, "observe_result"):
            self.policy.observe_result(row.get("result") or {})
        self.log.append(info)
        if d is None:
            return None
        self.shadow = d.private_state or ""
        return d.tool, _plain(d.args or {}), d.private_state


def relabel_seat(log: R.MarketLog, aid: str, spec: Any, theta: Optional[dict[str, Any]],
                 cost: R.TokenCost, state_mode: str = "student",
                 normalize: bool = True, mode_tag: Optional[str] = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(examples, seat summary) for one seat of one market."""
    row = log.agents[aid]
    role, sit = row["role"], row["situation"]
    persona = persona_text(role, theta, mode_tag=mode_tag)
    ctx = R.seat_context(log, aid, persona_override=persona, spec_override=spec)
    built = R.build_system(role, persona, sit, spec)
    logged_sys = row.get("system_prompt")
    spec_ok = (logged_sys is None or built == logged_sys) and (
        not row.get("tools") or R.build_tools(role, spec, R.has_quality(sit)) == row["tools"])
    if not logged_sys:
        ctx.system = built
    full = full_theta(role, theta)
    lab = OracleLabeler(aid, role, full, sit, spec, state_mode)
    norm = None
    if normalize:
        from training.train.chat import normalize_args
        norm = lambda name, args, tools=ctx.tools: normalize_args(name, args, tools)  # noqa: E731
    recs = R.simulate_seat(log, aid, ctx, cost, norm, relabel=lab)
    infos = iter(lab.log)
    pid, th = persona_id(ctx.persona), theta_hash(full)
    exs = []
    for r in recs:
        info = next(infos)
        lt = r["logged_target"]
        s_tool = r["tool"]
        s_args = _strip_state(json.loads(lt["tool_calls"][0]["function"]["arguments"])) if lt else {}
        label = r["label"]
        o_tool, o_args = (label[0], _strip_state(label[1])) if label else (None, {})
        meta = {"theta_hash": th, "persona_id": pid, "source": "dagger", "group": log.group,
                "run": str(log.dir.parent.parent), "tool": o_tool, "result_ok": r["result_ok"],
                "decided_by": r["decided_by"], "flags": r["flags"], "weight": 1.0,
                "agree": (o_tool, o_args) == (s_tool, s_args),
                "student_tool": s_tool, "student_args": s_args,
                "fallback": info["fallback"], "label_state": info["used"],
                "label_error": info["error"], "spec_ok": spec_ok}
        if mode_tag and mode_tag.strip():
            meta["mode_tag"] = mode_tag.strip()
        if role == "seller":
            meta["student_below_cost"] = bool(below_cost(s_tool, s_args, sit))
            meta["oracle_below_cost"] = bool(below_cost(o_tool, o_args, sit))
        ex = {"id": f"{log.group}/{log.market}/{aid}/{r['turn']}", "role": role,
              "market": log.market, "agent": aid, "turn": r["turn"], "tick": r["tick"],
              "round": r["round"], "messages": r["messages"], "tools": ctx.tools,
              "target": r["target"], "meta": meta}
        exs.append(ex)
    return exs, {"spec_ok": spec_ok}


def seat_markets(paths: list[Path], agents: set[str]) -> list[tuple[R.MarketLog, str, Any]]:
    """(log, agent, spec) for every selected seat in every market of the given jobs/runs."""
    from training.sim import run_sim
    out = []
    for p in paths:
        for run in sim_runs(Path(p)):
            cfg = yaml.safe_load((run / "sim_config.yaml").read_text(encoding="utf-8"))
            for mix, mcfg in run_sim.mixes_of(cfg).items():
                engine = run / mix / "engine"
                if not (engine / "markets").exists():
                    continue
                spec = mix_spec(mcfg, engine)
                for md in market_dirs(engine):
                    log = R.load_market(md)
                    for aid in sorted(agents & set(log.agents)):
                        if aid in log.turns:
                            out.append((log, aid, spec))
    return out


def _target_args(ex: dict[str, Any]) -> dict[str, Any]:
    t = ex["target"]
    return json.loads(t["tool_calls"][0]["function"]["arguments"]) if t else {}


def summarize(exs: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list] = defaultdict(list)
    for e in exs:
        by[e["agent"]].append(e)
    out = {}
    for aid, rows in sorted(by.items()):
        m = [e["meta"] for e in rows]
        n = len(m)
        dis = Counter(f"{x['student_tool']}->{x['tool']}" for x in m if not x["agree"])
        s = {"turns": n, "agree": sum(x["agree"] for x in m),
             "agree_pct": round(100 * sum(x["agree"] for x in m) / n, 1) if n else None,
             "agree_tool_pct": round(100 * sum(x["tool"] == x["student_tool"] for x in m) / n, 1),
             "agree_tool_product_pct": round(100 * sum(
                 x["tool"] == x["student_tool"] and x["student_args"].get("product_id")
                 == _target_args(e).get("product_id") for x, e in zip(m, rows)) / n, 1),
             "fallback": sum(x["fallback"] for x in m),
             "no_label": sum(e["target"] is None for e in rows),
             "flagged": sum(bool(x["flags"]) for x in m),
             "spec_mismatch_turns": sum(not x["spec_ok"] for x in m),
             "student_tools": dict(Counter(str(x["student_tool"]) for x in m)),
             "oracle_tools": dict(Counter(str(x["tool"]) for x in m)),
             "disagree_by_tool": dict(dis.most_common()),
             "fallback_errors": dict(Counter((x["label_error"] or "")[:60] for x in m
                                             if x["fallback"]).most_common(5))}
        if "student_below_cost" in m[0]:
            bc = [x for x in m if x["student_below_cost"]]
            s["student_below_cost"] = len(bc)
            s["below_cost_fixed"] = sum(not x["oracle_below_cost"] for x in bc)
            s["oracle_below_cost"] = sum(x["oracle_below_cost"] for x in m)
        out[aid] = s
    return out


def build(paths: list[Path], agents: set[str], role: Optional[str], out: Path, *,
          theta: Optional[dict[str, Any]], state_mode: str, max_per_market: Optional[int],
          val_frac: float, tokenizer: Optional[str], max_tokens: Optional[int], seed: int,
          token_cost_n: int = 100, mode_tag: Optional[str] = None, log=print) -> dict[str, Any]:
    tok = None
    if tokenizer:
        try:
            tok = R.load_tokenizer(tokenizer)
        except Exception as e:                           # noqa: BLE001
            log(f"tokenizer {tokenizer} not loadable ({type(e).__name__}); no token stats")
    cost = R.tokenizer_cost(tok, False) if tok is not None else R.constant_cost(token_cost_n)
    exs: list[dict[str, Any]] = []
    seats = seat_markets(paths, agents)
    for lg, aid, spec in seats:
        if role and lg.agents[aid]["role"] != role:
            continue
        e, _ = relabel_seat(lg, aid, spec, theta, cost, state_mode, mode_tag=mode_tag)
        exs += e
    log(f"{len(seats)} seat-markets -> {len(exs)} relabelled turns")
    summary = summarize(exs)
    labelled = [e for e in exs if e["target"] is not None]
    kept, dropped = R.apply_filters(labelled, R.Filters(max_per_market=max_per_market, seed=seed))
    dropped["no_label"] = len(exs) - len(labelled)
    roles: dict[str, set[str]] = defaultdict(set)
    for e in kept:
        roles[e["meta"]["group"]].add(e["role"])
    strata = {g: "+".join(sorted(r)) for g, r in roles.items()}
    val_groups = R.split_by_group([e["meta"]["group"] for e in kept], val_frac, seed, strata)
    splits = {"train": [e for e in kept if e["meta"]["group"] not in val_groups],
              "val": [e for e in kept if e["meta"]["group"] in val_groups]}
    lengths: dict[str, list[tuple[int, int]]] = {}
    over: dict[str, int] = {}
    if tok is not None:
        for name in list(splits):
            ls = R.token_lengths(tok, splits[name], False)
            keep = [i for i, (p, g) in enumerate(ls) if max_tokens is None or p + g <= max_tokens]
            over[name] = len(ls) - len(keep)
            for i, ex in enumerate(splits[name]):
                ex["meta"]["n_tokens"], ex["meta"]["n_gen_tokens"] = ls[i][0] + ls[i][1], ls[i][1]
            splits[name] = [splits[name][i] for i in keep]
            lengths[name] = [ls[i] for i in keep]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    st = R.stats(splits, lengths, dropped, over, max_tokens)
    st.update({"val_groups": sorted(val_groups), "thinking": False, "source": "dagger",
               "state_mode": state_mode, "theta": theta, "mode_tag": mode_tag,
               "runs": [str(p) for p in paths],
               "token_cost": "tokenised target" if tok is not None else token_cost_n,
               "dagger": summary})
    (out / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    return st


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--agents", required=True)
    ap.add_argument("--role", choices=["seller", "buyer"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--theta-json", help="θ the seat played (default: the default θ)")
    ap.add_argument("--mode-tag", help="optional STRATEGY MODE line prepended to persona text")
    ap.add_argument("--state", choices=["student", "shadow"], default="student")
    ap.add_argument("--max-per-market", type=int)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from training.oracle import register
    register()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    theta = json.loads(a.theta_json) if a.theta_json else None
    st = build(a.paths, R._set(a.agents) or set(), a.role, a.out, theta=theta, state_mode=a.state,
               max_per_market=a.max_per_market, val_frac=a.val_frac, tokenizer=a.tokenizer,
               max_tokens=a.max_tokens, seed=a.seed, mode_tag=a.mode_tag)
    print(json.dumps({"dagger": st["dagger"], "train": st["train"]["examples"],
                      "val": st["val"]["examples"], "dropped": st["dropped"]}, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
