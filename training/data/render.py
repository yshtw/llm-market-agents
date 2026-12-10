#!/usr/bin/env python3
"""Engine trajectories -> SFT examples, rendered exactly as LLMPolicy would have prompted.

    python -m training.data.render RUN_DIR [RUN_DIR ...] --out training/data/datasets/NAME \
        [--agents oracle_seller,oracle_buyer | --owners oracle | --strategies oracle_seller] \
        [--roles seller] [--drop-tools wait] [--wait-weight 0.3] [--max-per-market 40] \
        [--val-frac 0.1] [--max-tokens 32768] [--tokenizer Qwen/Qwen3.5-4B] [--thinking]

RUN_DIR: any folder containing engine run folders (`.../markets/<id>/events.jsonl`, written
with `save_trajectories: true`), e.g. the output of training/data/gen_trajectories.py.
Writes train.jsonl, val.jsonl (split by market group: the rotations of one market never
straddle the split) and stats.json. One line per decision turn:

    {id, role, market, agent, turn, tick, round, messages, tools, target, meta}

`messages` is the exact list LLMPolicy.decide would send (system, the last `history_turns`
turns as user / assistant-with-tool_call / tool, the current observation), `tools` the
role's tool schemas in that market, `target` the assistant message with one tool call
whose arguments end with `private_state` (as the engine replays them).

How a scripted (oracle) seat is turned into an LLM seat - see `simulate_seat`:
  * observation: the logged one, with the seller's `you.stock` rebuilt for the moment the
    observation was taken (the engine logs a live dict that later actions of the same turn
    have already changed), plus `output_tokens_left_this_round` = round budget minus the
    tokens this agent's earlier replies of the round would have cost (`token_cost`; default:
    the tokenised generated text of the target, `<|im_end|>` included);
  * system prompt / tools: adlmarket.prompts.system_prompt / adlmarket.tools.build_tools with
    the market spec recorded at generation time and the persona of the θ actually played;
  * history: LLMPolicy's own bookkeeping (call ids `call_<n>`, `last_action_result` only after
    a turn without a call, private_state cut to private_state_chars, round-budget waits).
LLM seats (controller llm) are replayed from their own logs the same way.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from adlmarket.config import MarketSpec
from adlmarket.policies import MIN_CALL_TOKENS, _without_board
from adlmarket.prompts import PERSONA_CLOSE, PERSONA_OPEN, observation_message, system_prompt
from adlmarket.tools import build_tools

from training.data.persona import persona_id, persona_text
from training.data.seats import load_meta, situation_sha

ROOT = Path(__file__).resolve().parents[2]
TokenCost = Callable[[dict[str, Any]], int]
Relabel = Callable[[dict[str, Any], dict[str, Any], str], Optional[tuple[str, dict[str, Any], Optional[str]]]]


# --------------------------------------------------------------------- run folders ---

def market_dirs(roots: Iterable[Path]) -> list[Path]:
    out = []
    for root in roots:
        root = Path(root)
        found = sorted({p.parent for p in root.rglob("events.jsonl") if p.parent.parent.name == "markets"})
        out += found
    return out


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class MarketLog:
    dir: Path
    market: str
    group: str                       # run + market id without its rotation suffix
    agents: dict[str, dict[str, Any]]
    turns: dict[str, list[dict[str, Any]]]
    initial: dict[str, Any]
    trades: list[dict[str, Any]]
    scores: dict[str, dict[str, Any]]
    meta: list[dict[str, Any]] = field(default_factory=list)


def load_market(mdir: Path) -> MarketLog:
    mdir = Path(mdir)
    agents = {r["agent"]: r for r in _jsonl(mdir / "agents.jsonl")}
    turns: dict[str, list[dict[str, Any]]] = defaultdict(list)
    initial: dict[str, Any] = {}
    for row in _jsonl(mdir / "events.jsonl"):
        if row.get("type") == "turn":
            turns[row["agent"]].append(row)
        elif row.get("type") == "market_start":
            initial = row["initial"]
    for rows in turns.values():
        rows.sort(key=lambda r: (r["tick"], r.get("free_action", 0)))
    final = json.loads((mdir / "final.json").read_text(encoding="utf-8")) if (mdir / "final.json").exists() else {}
    scores = {}
    if (mdir / "scores.json").exists():
        scores = {r["agent"]: r for r in json.loads((mdir / "scores.json").read_text(encoding="utf-8"))}
    run_dir = mdir.parent.parent
    base = mdir.name.rsplit("_r", 1)[0] if "_r" in mdir.name else mdir.name
    rel = "/".join(run_dir.resolve().parts[-3:])
    return MarketLog(mdir, mdir.name, f"{rel}/{base}", agents, dict(turns), initial,
                     final.get("trades", []), scores, load_meta(run_dir))


def seat_meta(log: MarketLog, agent: str) -> Optional[dict[str, Any]]:
    """The render_meta.json record of this seat (θ + spec), matched on agent id + situation."""
    sha = situation_sha(log.agents[agent]["situation"])
    for r in log.meta:
        if r["agent"] == agent and r["situation_sha"] == sha:
            return r
    return None


# --------------------------------------------------------------- engine mirrors ---

def has_quality(situation: dict[str, Any]) -> bool:
    return bool(situation.get("your_low_grade_unit_cost")) or "low_grade_utility" in situation


def build_system(role: str, persona: str, situation: dict[str, Any], spec: MarketSpec) -> str:
    """engine.Runner._policy's system prompt for an LLM seat."""
    return system_prompt(role, persona, situation, spec.history_turns,
                         quality=spec.schema_.quality if has_quality(situation) else None,
                         overview=spec.market_overview != "none",
                         board=spec.channels.board, buyer_values=spec.buyer_values,
                         swaps=spec.buyer_swaps, excess=spec.scoring.allow_excess_purchase,
                         free_messages=spec.rounds.free_messages,
                         round_tokens=spec.rounds.output_tokens_per_round)


def swap_persona(system: str, persona: str) -> str:
    """Replace the persona section of a rendered system prompt (prompts.system_prompt layout)."""
    head, rest = system.split(f"\n{PERSONA_OPEN}\n", 1)
    _, tail = rest.split(f"\n{PERSONA_CLOSE}\n", 1)
    return f"{head}\n{PERSONA_OPEN}\n{persona.strip()}\n{PERSONA_CLOSE}\n{tail}"


def stock_at(log: MarketLog, seller: str, tick: int) -> Optional[dict[str, int]]:
    """A seller's stock when the observation of `tick` was taken (before that tick's trades)."""
    book = next((s for s in log.initial.get("sellers", []) if s["id"] == seller), None)
    if book is None:
        return None
    stock = dict(book["stock"])
    for t in log.trades:
        if t["seller"] == seller and t["tick"] < tick:
            stock[t["product"]] -= t["qty"]
    return stock


def fixed_observation(log: MarketLog, row: dict[str, Any]) -> dict[str, Any]:
    obs = copy.deepcopy(row["observation"])
    if row["role"] == "seller" and isinstance(obs.get("you"), dict) and "stock" in obs["you"]:
        st = stock_at(log, row["agent"], row["tick"])
        if st is not None:
            obs["you"]["stock"] = st
    return obs


# ------------------------------------------------------------------ seat replay ---

@dataclass
class SeatContext:
    role: str
    system: str
    tools: list[dict[str, Any]]
    spec: MarketSpec
    persona: str
    theta_hash: Optional[str]
    source: str                      # where θ / spec came from: meta | logged | default


def _call_args(args: dict[str, Any], state: Optional[str]) -> dict[str, Any]:
    out = dict(args)
    if state is not None:
        out["private_state"] = state
    return out


def _assistant(tool: str, call_id: str, args: dict[str, Any], text: Optional[str] = None) -> dict[str, Any]:
    return {"role": "assistant", "content": text or None, "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)}}]}


def _llm_state(row: dict[str, Any], prev_state: str) -> Optional[str]:
    """private_state an LLM call carried (None: none given). From the raw arguments when they
    were logged whole (< 500 chars), else inferred from the persisted state."""
    llm = row.get("llm") or {}
    raw = llm.get("raw_arguments")
    if raw and len(raw) < 500:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                st = parsed.get("private_state")
                return st if st is None or isinstance(st, str) else json.dumps(st, ensure_ascii=False)
        except ValueError:
            pass
    ps = row.get("private_state")
    return ps if isinstance(ps, str) and ps != prev_state else None


def simulate_seat(log: MarketLog, agent: str, ctx: SeatContext, token_cost: TokenCost,
                  normalize: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None,
                  relabel: Optional[Relabel] = None,
                  ) -> list[dict[str, Any]]:
    """Replay one seat through LLMPolicy's bookkeeping; one record per decision turn:
    {turn, tick, round, messages, target, decided_by, flags}.

    `relabel(row, obs as shown, private_state as shown)` -> (tool, args, new state) or None
    (DAgger, training/data/dagger.py): the history keeps the logged calls, but the target
    becomes the returned call (normalized when `normalize` is given; None: no target); the
    record then also carries `logged_target` and `label`."""
    spec = ctx.spec
    limit = spec.rounds.output_tokens_per_round
    hist: list[list[dict[str, Any]]] = []
    state, last_result = "", None
    n_turn, call_id, skipped = 0, None, False
    left, cur_round = None, None
    out = []
    for row in log.turns.get(agent, []):
        if row.get("free_action"):
            raise NotImplementedError("free_messages > 0 is not modelled")
        llm = row.get("llm") or None
        if row["round"] != cur_round:
            cur_round, left = row["round"], limit
        obs = fixed_observation(log, row)
        if limit:
            if llm is not None and "output_tokens_left_this_round" in obs:
                left = obs["output_tokens_left_this_round"]
            obs["output_tokens_left_this_round"] = left
        result = row["result"]
        flags: list[str] = []

        # The round's output budget is used up: the engine waits for the agent without a
        # model call, then calls observe_result (it appends the stale pending call's tool msg).
        spent_out = limit is not None and left is not None and left < MIN_CALL_TOKENS
        if (llm or {}).get("outcome") == "round_budget_used" or spent_out:
            if not skipped:
                pend = []
                if call_id:
                    pend = [{"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(result, ensure_ascii=False)}]
                    last_result = None
                else:
                    last_result = result
                hist.append(pend)
            continue

        n_turn += 1
        user = {"role": "user", "content": observation_message(obs, state, last_result)}
        keep = min(spec.history_turns, len(hist))
        if llm is not None and llm.get("history_turns_shown") is not None:
            if llm["history_turns_shown"] != keep:
                flags.append("context_cut")
            keep = min(keep, llm["history_turns_shown"])
        past = [m for turn in hist[len(hist) - keep:] for m in turn]
        messages = [{"role": "system", "content": ctx.system}, *past, user]

        if llm is not None and llm.get("outcome") not in (None, "accepted"):
            skipped = True                       # infra failure: nothing enters the history
            continue
        skipped = False
        if llm is not None and llm.get("length_retries"):
            flags.append("length_retry")         # the logged prompt carried the length nudge

        tool, args = row["tool"], dict(row["args"] or {})
        text = (llm or {}).get("text") if llm is not None else None
        if llm is not None:
            new_state = _llm_state(row, state) if tool else None
        else:
            ps = row.get("private_state")
            new_state = ps if isinstance(ps, str) else (json.dumps(ps, ensure_ascii=False) if ps is not None else None)
        if new_state is not None and not isinstance(new_state, str):
            new_state = json.dumps(new_state, ensure_ascii=False)

        label = relabel(row, copy.deepcopy(obs), state) if relabel is not None else None
        target = None
        pending = [user]
        if tool:
            call_id = f"call_{n_turn}"
            cargs = _call_args(args, new_state)
            if normalize is not None and llm is None:
                cargs = normalize(tool, cargs)
                if new_state is not None:
                    new_state = cargs.get("private_state", new_state)
            target = _assistant(tool, call_id, cargs, text)
            pending.append(target)
            pending.append({"role": "tool", "tool_call_id": call_id,
                            "content": json.dumps(result, ensure_ascii=False)})
            last_result = None
        else:
            call_id = None
            pending.append({"role": "assistant", "content": text or ""})
            last_result = result
        if spec.history_board == "latest":
            pending[0] = _without_board(pending[0])
        hist.append(pending)
        if new_state is not None:
            state = new_state[: spec.private_state_chars]

        if limit and left is not None:
            spent = int(llm.get("output_tokens_spent") or 0) if llm is not None else (
                token_cost(target) if target else 0)
            left = max(0, left - spent)
        rec = {"turn": n_turn, "tick": row["tick"], "round": row["round"],
               "messages": messages, "target": target, "tool": tool,
               "decided_by": "llm" if llm is not None else "scripted", "flags": flags,
               "result_ok": bool(result.get("ok"))}
        if relabel is not None:
            rec["logged_target"], rec["label"], rec["target"] = target, label, None
            if label is not None:
                ltool, largs, lstate = label
                lcargs = _call_args(largs, lstate)
                if normalize is not None:
                    lcargs = normalize(ltool, lcargs)
                rec["target"] = _assistant(ltool, f"call_{n_turn}", lcargs)
        out.append(rec)
    return out


# ------------------------------------------------------------------ seat context ---

PersonaFn = Callable[[str, Optional[dict[str, Any]]], str]


def seat_context(log: MarketLog, agent: str, persona_fn: Optional[PersonaFn] = None,
                 persona_override: Optional[str] = None,
                 spec_override: Optional[MarketSpec] = None) -> SeatContext:
    row = log.agents[agent]
    role, sit = row["role"], row["situation"]
    meta = seat_meta(log, agent)
    spec = spec_override or (MarketSpec(**meta["spec"]) if meta and meta.get("spec") else None)
    theta = meta["theta"] if meta else None
    source = "meta" if meta else "default"
    if row.get("system_prompt"):                         # an LLM seat: its own prompt
        system = row["system_prompt"]
        if persona_override is not None:
            system = swap_persona(system, persona_override)
        persona = system.split(f"\n{PERSONA_OPEN}\n", 1)[1].split(f"\n{PERSONA_CLOSE}\n", 1)[0]
        if spec is None:
            raise ValueError(f"{log.dir}: {agent}: no market spec (render_meta.json or --spec)")
        source = "logged"
    else:
        if spec is None:
            raise ValueError(f"{log.dir}: {agent}: no render_meta.json record; generate with "
                             f"training/data/gen_trajectories.py or pass --spec")
        if persona_override is not None:
            persona = persona_override
        else:
            fn = persona_fn or (lambda r, t: persona_text(r, t, fill_defaults=t is None))
            persona = fn(role, theta)
        system = build_system(role, persona, sit, spec)
    tools = row.get("tools") or build_tools(role, spec, has_quality(sit))
    return SeatContext(role, system, tools, spec, persona.strip(),
                       meta["theta_hash"] if meta else None, source)


# ------------------------------------------------------------------- selection ---

@dataclass
class Selection:
    agents: Optional[set[str]] = None
    owners: Optional[set[str]] = None
    strategies: Optional[set[str]] = None
    roles: Optional[set[str]] = None
    controllers: Optional[set[str]] = None

    def match(self, row: dict[str, Any]) -> bool:
        if self.agents and row["agent"] not in self.agents:
            return False
        if self.owners and row.get("owner") not in self.owners:
            return False
        if self.strategies and row.get("strategy") not in self.strategies:
            return False
        if self.roles and row["role"] not in self.roles:
            return False
        if self.controllers and row.get("controller") not in self.controllers:
            return False
        return True


def default_selection() -> Selection:
    return Selection(strategies={"oracle_seller", "oracle_buyer"})


# --------------------------------------------------------------------- examples ---

def examples_from_market(log: MarketLog, sel: Selection, token_cost: TokenCost,
                         persona_fn: Optional[PersonaFn] = None,
                         persona_override: Optional[str] = None,
                         spec_override: Optional[MarketSpec] = None,
                         normalize: bool = True) -> list[dict[str, Any]]:
    out = []
    for agent, row in log.agents.items():
        if not sel.match(row) or agent not in log.turns:
            continue
        ctx = seat_context(log, agent, persona_fn, persona_override, spec_override)
        norm = None
        if normalize:
            from training.train.chat import normalize_args
            norm = lambda name, args, tools=ctx.tools: normalize_args(name, args, tools)  # noqa: E731
        recs = simulate_seat(log, agent, ctx, token_cost, norm)
        score = {k: v for k, v in log.scores.get(agent, {}).items()
                 if k in ("raw", "normalized", "profit", "surplus", "units", "model_failures",
                          "no_call_turns")}
        pid = persona_id(ctx.persona)
        for r in recs:
            if r["target"] is None:
                continue
            ex_id = f"{log.group}/{log.market}/{agent}/{r['turn']}"
            out.append({
                "id": ex_id, "role": ctx.role, "market": log.market, "agent": agent,
                "turn": r["turn"], "tick": r["tick"], "round": r["round"],
                "messages": r["messages"], "tools": ctx.tools, "target": r["target"],
                "meta": {"theta_hash": ctx.theta_hash, "persona_id": pid, "source": ctx.source,
                         "group": log.group, "run": str(log.dir.parent.parent),
                         "tool": r["tool"], "result_ok": r["result_ok"],
                         "decided_by": r["decided_by"], "flags": r["flags"], "weight": 1.0,
                         **{f"score_{k}": v for k, v in score.items()}}})
    return out


def example_hash(ex: dict[str, Any]) -> str:
    blob = json.dumps([ex["messages"], ex["tools"], ex["target"]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def split_by_group(groups: list[str], val_frac: float, seed: int,
                   strata: Optional[dict[str, str]] = None) -> set[str]:
    """The groups that go to val: deterministic, per stratum (e.g. the role of the group's
    examples) so every stratum is represented; at least one group per stratum with > 1 group."""
    by: dict[str, list[str]] = defaultdict(list)
    for g in sorted(set(groups)):
        by[(strata or {}).get(g, "")].append(g)
    out: set[str] = set()
    for key in sorted(by):
        gs = by[key]
        if val_frac <= 0 or len(gs) < 2:
            continue
        rng = random.Random(f"split:{seed}:{key}")
        rng.shuffle(gs)
        out |= set(gs[:max(1, round(val_frac * len(gs)))])
    return out


@dataclass
class Filters:
    keep_tools: Optional[set[str]] = None
    drop_tools: Optional[set[str]] = None
    wait_weight: float = 1.0
    wait_keep: float = 1.0           # fraction of wait examples kept (random, seeded)
    max_per_market: Optional[int] = None
    dedupe: bool = True
    drop_flagged: bool = True        # LLM-seat turns whose prompt we cannot reproduce exactly
    drop_failed: bool = False        # turns whose action the engine rejected
    seed: int = 0


def apply_filters(exs: list[dict[str, Any]], f: Filters) -> tuple[list[dict[str, Any]], Counter]:
    dropped: Counter = Counter()
    rng = random.Random(f"filters:{f.seed}")
    out, seen = [], set()
    for ex in exs:
        tool = ex["target"]["tool_calls"][0]["function"]["name"]
        if f.keep_tools and tool not in f.keep_tools:
            dropped["tool_not_kept"] += 1
            continue
        if f.drop_tools and tool in f.drop_tools:
            dropped["tool_dropped"] += 1
            continue
        if f.drop_flagged and ex["meta"]["flags"]:
            dropped["flagged"] += 1
            continue
        if f.drop_failed and not ex["meta"]["result_ok"]:
            dropped["failed_action"] += 1
            continue
        if tool == "wait":
            if f.wait_keep < 1.0 and rng.random() >= f.wait_keep:
                dropped["wait_subsampled"] += 1
                continue
            ex["meta"]["weight"] = f.wait_weight
        if f.dedupe:
            h = example_hash(ex)
            if h in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(h)
        out.append(ex)
    if f.max_per_market:
        by: dict[tuple[str, str], list] = defaultdict(list)
        for ex in out:
            by[(ex["meta"]["group"], ex["market"])].append(ex)
        capped = []
        for key in sorted(by):
            rows = by[key]
            if len(rows) > f.max_per_market:
                dropped["market_cap"] += len(rows) - f.max_per_market
                rows = sorted(random.Random(f"cap:{f.seed}:{key}").sample(rows, f.max_per_market),
                              key=lambda e: (e["agent"], e["turn"]))
            capped += rows
        out = capped
    return out, dropped


# ------------------------------------------------------------------------ tokens ---

def load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def tokenizer_cost(tok: Any, thinking: bool) -> TokenCost:
    from training.train import chat
    cache: dict[str, int] = {}

    def cost(target: dict[str, Any]) -> int:
        key = json.dumps(target, sort_keys=True)
        if key not in cache:
            cache[key] = len(chat.ids(tok, chat.generated_text(tok, target, thinking)))
        return cache[key]
    return cost


def constant_cost(n: int) -> TokenCost:
    return lambda target: n


def token_lengths(tok: Any, exs: list[dict[str, Any]], thinking: bool) -> list[tuple[int, int]]:
    """(prompt tokens, generated tokens) per example, real tokenizer + chat template + tools."""
    from training.train import chat
    out = []
    for ex in exs:
        p, g = chat.split_texts(tok, ex["messages"], ex["tools"], ex["target"], thinking)
        out.append((len(chat.ids(tok, p)), len(chat.ids(tok, g))))
    return out


def stats(exs_by_split: dict[str, list[dict[str, Any]]], lengths: dict[str, list[tuple[int, int]]],
          dropped: Counter, over: dict[str, int], max_tokens: Optional[int]) -> dict[str, Any]:
    edges = [0, 4096, 8192, 12288, 16384, 20480, 24576, 32768, 49152, 65536, 10 ** 9]
    st: dict[str, Any] = {"dropped": dict(dropped), "max_tokens": max_tokens,
                          "dropped_over_max_tokens": over}
    for split, exs in exs_by_split.items():
        by_role = Counter(e["role"] for e in exs)
        by_tool = Counter(f"{e['role']}:{e['target']['tool_calls'][0]['function']['name']}" for e in exs)
        totals = [p + g for p, g in lengths.get(split, [])]
        hist = Counter()
        for t in totals:
            for lo, hi in zip(edges, edges[1:]):
                if lo <= t < hi:
                    hist[f"{lo}-{hi if hi < 10 ** 9 else 'inf'}"] += 1
        gens = [g for _, g in lengths.get(split, [])]
        st[split] = {
            "examples": len(exs), "markets": len({(e["meta"]["group"], e["market"]) for e in exs}),
            "groups": len({e["meta"]["group"] for e in exs}),
            "by_role": dict(by_role), "by_role_tool": dict(sorted(by_tool.items())),
            "personas": len({e["meta"]["persona_id"] for e in exs}),
            "tokens": ({"max": max(totals), "mean": round(sum(totals) / len(totals)),
                        "p50": sorted(totals)[len(totals) // 2],
                        "p90": sorted(totals)[int(len(totals) * 0.9)],
                        "share_over_16k": round(sum(t > 16384 for t in totals) / len(totals), 4),
                        "share_over_32k": round(sum(t > 32768 for t in totals) / len(totals), 4),
                        "gen_mean": round(sum(gens) / len(gens), 1), "gen_max": max(gens),
                        "histogram": {k: hist[k] for k in sorted(hist, key=lambda s: int(s.split('-')[0]))}}
                       if totals else None),
        }
    return st


# --------------------------------------------------------------------------- CLI ---

def _set(s: Optional[str]) -> Optional[set[str]]:
    return {x.strip() for x in s.split(",") if x.strip()} if s else None


def build_dataset(runs: list[Path], out: Path, sel: Selection, filt: Filters, *,
                  tokenizer: Optional[str], thinking: bool, token_cost_n: Optional[int],
                  val_frac: float, max_tokens: Optional[int], persona_file: Optional[Path] = None,
                  spec: Optional[MarketSpec] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    tok = load_tokenizer(tokenizer) if tokenizer else None
    if token_cost_n is not None:
        cost = constant_cost(token_cost_n)
    elif tok is not None:
        cost = tokenizer_cost(tok, thinking)
    else:
        raise SystemExit("give --tokenizer (token cost from the tokenised target) or --token-cost N")
    persona_override = persona_file.read_text(encoding="utf-8") if persona_file else None
    exs: list[dict[str, Any]] = []
    mdirs = market_dirs(runs)
    for i, md in enumerate(mdirs):
        exs += examples_from_market(load_market(md), sel, cost, persona_override=persona_override,
                                    spec_override=spec)
    log(f"{len(mdirs)} markets -> {len(exs)} raw examples")
    exs, dropped = apply_filters(exs, filt)
    roles: dict[str, set[str]] = defaultdict(set)
    for e in exs:
        roles[e["meta"]["group"]].add(e["role"])
    strata = {g: "+".join(sorted(r)) for g, r in roles.items()}
    val_groups = split_by_group([e["meta"]["group"] for e in exs], val_frac, filt.seed, strata)
    splits = {"train": [e for e in exs if e["meta"]["group"] not in val_groups],
              "val": [e for e in exs if e["meta"]["group"] in val_groups]}
    lengths: dict[str, list[tuple[int, int]]] = {}
    over: dict[str, int] = {}
    if tok is not None:
        for name in list(splits):
            ls = token_lengths(tok, splits[name], thinking)
            keep = [i for i, (p, g) in enumerate(ls) if max_tokens is None or p + g <= max_tokens]
            over[name] = len(ls) - len(keep)
            for i, ex in enumerate(splits[name]):
                ex["meta"]["n_tokens"] = ls[i][0] + ls[i][1]
                ex["meta"]["n_gen_tokens"] = ls[i][1]
            splits[name] = [splits[name][i] for i in keep]
            lengths[name] = [ls[i] for i in keep]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    st = stats(splits, lengths, dropped, over, max_tokens)
    st["val_groups"] = sorted(val_groups)
    st["thinking"] = thinking
    st["token_cost"] = token_cost_n if token_cost_n is not None else "tokenised target"
    st["runs"] = [str(r) for r in runs]
    (out / "stats.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--agents"), ap.add_argument("--owners"), ap.add_argument("--strategies")
    ap.add_argument("--controllers")
    ap.add_argument("--roles", help="seller,buyer")
    ap.add_argument("--keep-tools"), ap.add_argument("--drop-tools")
    ap.add_argument("--wait-weight", type=float, default=1.0)
    ap.add_argument("--wait-keep", type=float, default=1.0)
    ap.add_argument("--max-per-market", type=int)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--drop-failed", action="store_true", help="drop turns the engine rejected")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--tokenizer", default=None, help="e.g. Qwen/Qwen3.5-4B (needed for stats, "
                                                      "--max-tokens and the default token cost)")
    ap.add_argument("--token-cost", type=int, help="fixed output tokens per reply for "
                                                   "output_tokens_left_this_round")
    ap.add_argument("--thinking", action="store_true", help="render with enable_thinking=True")
    ap.add_argument("--persona-file", type=Path, help="use this persona for every seat")
    ap.add_argument("--spec", type=Path, help="market spec JSON for runs without render_meta.json")
    a = ap.parse_args(argv)
    sel = Selection(_set(a.agents), _set(a.owners), _set(a.strategies), _set(a.roles), _set(a.controllers))
    if not any([sel.agents, sel.owners, sel.strategies, sel.controllers]):
        sel.strategies = default_selection().strategies
    filt = Filters(_set(a.keep_tools), _set(a.drop_tools), a.wait_weight, a.wait_keep,
                   a.max_per_market, not a.no_dedupe, True, a.drop_failed, a.seed)
    spec = MarketSpec(**json.loads(a.spec.read_text())) if a.spec else None
    st = build_dataset(a.runs, a.out, sel, filt, tokenizer=a.tokenizer, thinking=a.thinking,
                       token_cost_n=a.token_cost, val_frac=a.val_frac, max_tokens=a.max_tokens,
                       persona_file=a.persona_file, spec=spec)
    print(json.dumps({k: st[k] for k in ("train", "val", "dropped", "dropped_over_max_tokens")}, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
