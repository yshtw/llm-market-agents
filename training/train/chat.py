"""Chat-template rendering exactly as vLLM serves the agents, plus a Qwen3-coder tool-call
parser that mirrors vLLM's `qwen3_coder` parser (no torch / vLLM needed).

How vLLM 0.25 builds the prompt of an agent call (and how we build training text):
  * assistant `tool_calls[].function.arguments` arrive as JSON strings and are json-loaded
    into dicts before the HF chat template runs (the Qwen3.5 template iterates
    `arguments|items`); key order is kept;
  * `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
    enable_thinking=<agent.yaml reasoning>)`; with thinking off the generation prompt ends
    with `<think>\\n\\n</think>\\n\\n`;
  * the reply the model generates is `[reasoning]</think>\\n\\n` (thinking on only) +
    `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n...</function>\\n</tool_call>`
    and the end-of-turn token `<|im_end|>`; the parser turns V back into typed JSON values by
    the tool schema, and the engine replays that JSON in later turns.

A training example = prompt ids (tokenised prompt text, as vLLM tokenises it) + target ids
(the tokenised continuation up to and including `<|im_end|>`); the loss covers target ids only.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Optional

IM_END = "<|im_end|>"


# ----------------------------------------------------------------- template input ---

def template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-style messages -> what the HF template receives inside vLLM (arguments as dicts)."""
    out = []
    for m in messages:
        m = copy.deepcopy(m)
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
        out.append(m)
    return out


def target_message(target: dict[str, Any], with_reasoning: bool = True) -> dict[str, Any]:
    """The example's target as a template message (`reasoning` -> `reasoning_content`)."""
    t = {k: v for k, v in target.items() if k != "reasoning"}
    if with_reasoning and target.get("reasoning"):
        t["reasoning_content"] = target["reasoning"]
    return template_messages([t])[0]


def prompt_text(tok: Any, messages: list[dict[str, Any]], tools: Optional[list], thinking: bool) -> str:
    return tok.apply_chat_template(template_messages(messages), tools=tools or None,
                                   add_generation_prompt=True, enable_thinking=thinking,
                                   tokenize=False)


def full_text(tok: Any, messages: list[dict[str, Any]], tools: Optional[list],
              target: dict[str, Any], thinking: bool) -> str:
    return tok.apply_chat_template(template_messages(messages) + [target_message(target, thinking)],
                                   tools=tools or None, add_generation_prompt=False,
                                   enable_thinking=thinking, tokenize=False)


def split_texts(tok: Any, messages: list[dict[str, Any]], tools: Optional[list],
                target: dict[str, Any], thinking: bool) -> tuple[str, str]:
    """(prompt text, generated text incl. <|im_end|>). Raises if the template does not render
    the target as a pure continuation of the generation prompt."""
    p = prompt_text(tok, messages, tools, thinking)
    f = full_text(tok, messages, tools, target, thinking)
    if not f.startswith(p):
        raise ValueError("chat template: prompt is not a prefix of prompt + target")
    gen = f[len(p):]
    end = gen.rfind(IM_END)
    if end < 0:
        raise ValueError("chat template: target does not end with <|im_end|>")
    return p, gen[:end + len(IM_END)]


def generated_text(tok: Any, target: dict[str, Any], thinking: bool) -> str:
    """The text a model would generate for `target` (cheap: tiny context; the assistant turn
    rendering does not depend on the earlier messages)."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    return split_texts(tok, msgs, None, target, thinking)[1]


def ids(tok: Any, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def turn_starts(messages: list[dict[str, Any]]) -> list[int]:
    """Indices of the user messages that start each history turn (system at 0, current last)."""
    return [i for i, m in enumerate(messages[:-1]) if i > 0 and m["role"] == "user"]


def drop_oldest_turns(messages: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """The engine's context-overflow fallback: the oldest `n` history turns are removed
    (whole turns: user + assistant + tool), never part of a message."""
    starts = turn_starts(messages)
    if n <= 0 or not starts:
        return messages
    n = min(n, len(starts))
    cut_to = starts[n] if n < len(starts) else len(messages) - 1
    return [messages[0], *messages[cut_to:]]


def encode_example(tok: Any, ex: dict[str, Any], thinking: bool,
                   max_len: Optional[int] = None) -> Optional[dict[str, Any]]:
    """input_ids / n_prompt for one example. Over `max_len`: oldest history turns are dropped
    one by one as the engine does on context overflow; None if even no history is too long."""
    messages = ex["messages"]
    n_hist = len(turn_starts(messages))
    for drop in range(0, n_hist + 1):
        msgs = drop_oldest_turns(messages, drop)
        p, g = split_texts(tok, msgs, ex.get("tools"), ex["target"], thinking)
        p_ids, g_ids = ids(tok, p), ids(tok, g)
        if max_len is None or len(p_ids) + len(g_ids) <= max_len:
            return {"input_ids": p_ids + g_ids, "n_prompt": len(p_ids), "dropped_turns": drop,
                    "gen_text": g}
    return None


# ------------------------------------------------------------- tool-call parsing ---

_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNC = re.compile(r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL)
_PARAM = re.compile(r"<parameter=(.*?)(?:</parameter>|(?=<parameter=)|(?=</function>)|$)", re.DOTALL)


def _schema_props(tools: Optional[list], name: str) -> Optional[dict[str, Any]]:
    for t in tools or []:
        fn = t.get("function", t)
        if fn.get("name") == name:
            return (fn.get("parameters") or {}).get("properties") or {}
    return None


def _convert(value: str, name: str, props: Optional[dict[str, Any]]) -> Any:
    """vLLM qwen3_coder `_convert_param_value`: typed by the tool schema."""
    if value.lower() == "null":
        return None
    if not props or name not in props:
        return value
    typ = str(props[name].get("type", "string")).strip().lower() if isinstance(props[name], dict) else "string"
    if typ in ("string", "str", "text", "varchar", "char", "enum"):
        return value
    if typ.startswith(("int", "uint", "long", "short", "unsigned")):
        try:
            return int(value)
        except ValueError:
            return value
    if typ.startswith(("num", "float")):
        try:
            f = float(value)
            return f if f - int(f) != 0 else int(f)
        except (ValueError, OverflowError):
            return value
    if typ in ("boolean", "bool", "binary"):
        return value.lower() == "true"
    try:
        return json.loads(value)
    except ValueError:
        try:
            import ast
            return ast.literal_eval(value)
        except Exception:                               # noqa: BLE001
            return value


def parse_tool_calls(text: str, tools: Optional[list]) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    """(content before the first call, [(name, arguments), ...]) the way vLLM's qwen3_coder
    parser reads a finished reply (reasoning already split off by the reasoning parser)."""
    if "<tool_call>" not in text:
        return text, []
    content = text[:text.find("<tool_call>")]
    blocks = _CALL.findall(text)
    if not blocks:                                      # unterminated: parse what is there
        blocks = [text[text.find("<tool_call>") + len("<tool_call>"):]]
    calls = []
    for block in blocks:
        for m in _FUNC.finditer(block):
            body = m.group(1) if m.group(1) is not None else m.group(2)
            if ">" not in body:
                continue
            name, rest = body.split(">", 1)
            name = name.strip()
            props = _schema_props(tools, name)
            args: dict[str, Any] = {}
            for p in _PARAM.findall(rest):
                if ">" not in p:
                    continue
                k, v = p.split(">", 1)
                if v.startswith("\n"):
                    v = v[1:]
                if v.endswith("\n"):
                    v = v[:-1]
                args[k.strip()] = _convert(v, k.strip(), props)
            calls.append((name, args))
    return content, calls


def split_reasoning(gen: str) -> tuple[Optional[str], str]:
    """vLLM `qwen3` reasoning parser on generated text: text before `</think>` is reasoning."""
    if "</think>" in gen:
        r, rest = gen.split("</think>", 1)
        return r.replace("<think>", "").strip("\n"), rest.lstrip("\n")
    return None, gen


def render_value(v: Any) -> str:
    """The template's `args_value | string` (tojson for mappings / sequences)."""
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    return str(v)


def call_text(name: str, args: dict[str, Any]) -> str:
    body = "".join(f"<parameter={k}>\n{render_value(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def normalize_args(name: str, args: dict[str, Any], tools: Optional[list]) -> dict[str, Any]:
    """Arguments as the engine would replay them after the model emitted this call through
    the chat template and vLLM parsed it back (e.g. price 12.0 -> 12)."""
    _, calls = parse_tool_calls(call_text(name, args), tools)
    return calls[0][1]
