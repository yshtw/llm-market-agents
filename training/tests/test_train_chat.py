"""Chat-template rendering and loss masking with the real Qwen3.5 tokenizer.

Needs the Qwen/Qwen3.5-4B tokenizer files in the HF cache (no weights, no torch); skipped
otherwise. Set TRAIN_TOKENIZER to a local folder to use another copy.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from adlmarket.client import ModelClient

from training.data import minirun, render
from training.train import chat

TOK_NAME = os.environ.get("TRAIN_TOKENIZER", "Qwen/Qwen3.5-4B")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TOK_NAME, local_files_only=True)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"tokenizer {TOK_NAME} not available: {exc}")


@pytest.fixture(scope="module")
def examples(tok, tmp_path_factory):
    run = minirun.play(tmp_path_factory.mktemp("chat") / "A",
                       {"oracle_seller": "seller", "oracle_buyer": "buyer"}, as_llm=False)
    log = render.load_market(render.market_dirs([run])[0])
    exs = render.examples_from_market(log, render.default_selection(), render.tokenizer_cost(tok, False))
    by_tool: dict[str, dict] = {}
    for e in exs:                                             # one per tool, plus late turns
        by_tool.setdefault(e["target"]["tool_calls"][0]["function"]["name"], e)
    return list(by_tool.values()) + [e for e in exs if e["turn"] in (12, 30)]


def _template_ids(tok, messages, tools, thinking):
    out = tok.apply_chat_template(chat.template_messages(messages), tools=tools,
                                  add_generation_prompt=True, enable_thinking=thinking, tokenize=True)
    return list(out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out)


def test_supervised_span_is_the_tool_call(tok, examples):
    assert len(examples) >= 4
    for ex in examples:
        enc = chat.encode_example(tok, ex, thinking=False)
        gen = tok.decode(enc["input_ids"][enc["n_prompt"]:], skip_special_tokens=False)
        assert gen == enc["gen_text"]
        assert gen.startswith("<tool_call>\n<function=") and gen.endswith("</function>\n</tool_call><|im_end|>")
        fn = ex["target"]["tool_calls"][0]["function"]
        content, calls = chat.parse_tool_calls(gen[: -len(chat.IM_END)], ex["tools"])
        assert content == "" and calls == [(fn["name"], json.loads(fn["arguments"]))]
        assert [type(v) for v in calls[0][1].values()] == [type(v) for v in json.loads(fn["arguments"]).values()]
        # the engine's own fallback parser reads the same call out of the text
        tc = ModelClient._extract_tool_call(SimpleNamespace(content=gen[: -len(chat.IM_END)], tool_calls=None))
        assert tc.name == fn["name"]
        want = {k: v for k, v in json.loads(fn["arguments"]).items() if k != "private_state"}
        assert {k: v for k, v in tc.arguments.items() if k != "private_state"} == want


def test_prompt_prefix_matches_generation_prompt(tok, examples):
    for ex in examples:
        enc = chat.encode_example(tok, ex, thinking=False)
        ref = _template_ids(tok, ex["messages"], ex["tools"], False)
        assert enc["input_ids"][: enc["n_prompt"]] == ref
        # prompt + target tokenised apart == the whole text tokenised at once
        full = chat.full_text(tok, ex["messages"], ex["tools"], ex["target"], False)
        whole = chat.ids(tok, full)
        assert whole[: len(enc["input_ids"])] == enc["input_ids"]
        assert tok.decode(whole[len(enc["input_ids"]):]) == "\n"          # only the newline after <|im_end|>


def test_thinking_with_reasoning(tok, examples):
    ex = dict(examples[0])
    ex["target"] = {**ex["target"], "reasoning": "List the scarce product first."}
    enc = chat.encode_example(tok, ex, thinking=True)
    ref = _template_ids(tok, ex["messages"], ex["tools"], True)
    assert enc["input_ids"][: enc["n_prompt"]] == ref
    gen = enc["gen_text"]
    assert gen.startswith("List the scarce product first.\n</think>\n\n<tool_call>")
    reasoning, rest = chat.split_reasoning(gen)
    assert reasoning == "List the scarce product first." and rest.startswith("<tool_call>")
    # thinking on without a reasoning text: an empty think block is supervised
    enc2 = chat.encode_example(tok, examples[0], thinking=True)
    assert enc2["gen_text"].startswith("\n</think>\n\n<tool_call>")


def test_max_len_drops_oldest_turns(tok, examples):
    ex = max(examples, key=lambda e: len(e["messages"]))
    full = chat.encode_example(tok, ex, thinking=False)
    cut = chat.encode_example(tok, ex, thinking=False, max_len=len(full["input_ids"]) - 1)
    assert cut is not None and cut["dropped_turns"] >= 1 and len(cut["input_ids"]) < len(full["input_ids"])
    msgs = chat.drop_oldest_turns(ex["messages"], cut["dropped_turns"])
    assert msgs[0] == ex["messages"][0] and msgs[-1] == ex["messages"][-1]
    assert msgs[1]["role"] == "user" and len(ex["messages"]) - len(msgs) == 3 * cut["dropped_turns"]
    assert cut["gen_text"] == full["gen_text"]
    assert chat.encode_example(tok, ex, thinking=False, max_len=100) is None


def test_normalize_matches_template_round_trip(examples):
    tools = examples[0]["tools"]
    assert chat.normalize_args("set_price", {"product_id": "P30", "price": 12.0, "private_state": "x"},
                               tools) == {"product_id": "P30", "price": 12, "private_state": "x"}
    assert chat.normalize_args("send_message", {"to": "b1", "message": "5", "private_state": "\nline\n"},
                               [{"type": "function", "function": {"name": "send_message", "parameters": {
                                   "properties": {"to": {"type": "string"}, "message": {"type": "string"},
                                                  "private_state": {"type": "string"}}}}}]) == \
        {"to": "b1", "message": "5", "private_state": "\nline\n"}
