"""The oracle behind an OpenAI-compatible chat endpoint (no network): a stand-in "model" that
answers every LLMPolicy request with the oracle's decision as a native tool call.

Used to prove train/inference prompt parity (training/tests/test_render_parity.py): a seat
played by LLMPolicy + this backend logs the exact messages the engine sends
(`save_prompts`), which must equal what training/data/render.py renders from the same seat
played as a scripted oracle. It can also generate data directly in the LLM format.

The backend sees only what a model sees: the system prompt (the situation JSON) and the
messages; the oracle is rebuilt per (agent, system prompt) through the public factory
`training.oracle.STRATEGIES[name](agent, situation, spec)`, and its private_state is set
from `your_private_state` of the current observation before each `decide(obs)`.
The reply goes through the same text round trip as vLLM: the call is rendered as the
Qwen3.5 template renders a tool call and parsed back with the qwen3_coder rules.

    client = oracle_model_client({"oracle_seller": theta}, spec, token_cost)
    Runner(run, client=client, ...)          # agents with controller llm, model -> any ModelSpec
"""

from __future__ import annotations

import hashlib
import json
import threading
from types import SimpleNamespace
from typing import Any, Callable, Optional

from adlmarket.config import AgentSpec

from training.train.chat import call_text, parse_tool_calls

SITUATION_MARK = "YOUR SITUATION (fixed for this market; your own numbers are private):\n"
OBS_EXTRA = ("your_private_state", "last_action_result", "output_tokens_left_this_round")


def default_cost(arguments_json: str) -> int:
    """A deterministic stand-in for the reply's token count (tests)."""
    return 20 + len(arguments_json) // 3


class OracleChat:
    """Duck-types `openai.OpenAI().chat.completions.create`."""

    def __init__(self, thetas: dict[str, dict[str, Any]], spec: Any,
                 cost: Callable[[str], int] = default_cost,
                 strategies: Optional[dict[str, Callable[..., Any]]] = None):
        self.thetas = thetas
        self.spec = spec
        self.cost = cost
        self._strategies = strategies
        self._policies: dict[tuple[str, str], Any] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def _policy(self, system: str) -> Any:
        situation = json.loads(system.split(SITUATION_MARK, 1)[1])
        me = situation["your_id"]
        key = (me, hashlib.sha256(system.encode()).hexdigest())
        with self._lock:
            if key not in self._policies:
                import training.oracle as oracle
                table = self._strategies or oracle.STRATEGIES
                role = "seller" if "your_unit_cost" in situation else "buyer"
                agent = AgentSpec(id=me, role=role, controller="scripted",
                                  strategy=f"oracle_{role}", params=self.thetas.get(me, {}))
                self._policies[key] = table[f"oracle_{role}"](agent, situation, self.spec)
            return self._policies[key]

    def create(self, *, messages: list[dict[str, Any]], tools: Optional[list] = None,
               max_tokens: int = 8192, **_: Any) -> Any:
        self.calls += 1
        policy = self._policy(messages[0]["content"])
        obs = json.loads(messages[-1]["content"])
        state = obs.get("your_private_state") or ""
        for k in OBS_EXTRA:
            obs.pop(k, None)
        policy.private_state = state
        d = policy.decide(obs)
        args = dict(d.args)
        if d.private_state is not None:
            args["private_state"] = d.private_state
        _, calls = parse_tool_calls(call_text(d.tool, args), tools)
        name, parsed = calls[0]
        raw = json.dumps(parsed, ensure_ascii=False)
        n = self.cost(raw)
        call = SimpleNamespace(id="x", type="function", function=SimpleNamespace(name=name, arguments=raw))
        msg = SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None)
        usage = SimpleNamespace(prompt_tokens=0, completion_tokens=n, completion_tokens_details=None,
                                prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                               usage=usage)


def oracle_model_client(thetas: dict[str, dict[str, Any]], spec: Any,
                        cost: Callable[[str], int] = default_cost) -> Any:
    """An adlmarket ModelClient whose endpoint is the oracle (the client's own request
    building, tool-call extraction and usage accounting run unchanged)."""
    from adlmarket.client import ModelClient
    client = ModelClient(api_key="EMPTY", base_url="http://oracle.invalid/v1", timeout=5,
                         retry_limit=0, min_interval=0.0)
    backend = OracleChat(thetas, spec, cost)
    client._openai_for = lambda base_url=None, api_key=None: backend      # type: ignore[assignment]
    client.backend = backend                                              # type: ignore[attr-defined]
    return client


def target_cost(cost: Callable[[str], int]) -> Callable[[dict[str, Any]], int]:
    """The same cost as a render.py TokenCost (on the target message's arguments JSON)."""
    return lambda target: cost(target["tool_calls"][0]["function"]["arguments"])
