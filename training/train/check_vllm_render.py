#!/usr/bin/env python3
"""Check our prompt tokenisation against a running vLLM server (its /tokenize endpoint
applies the served chat template to messages + tools exactly as for a chat request).

    python -m training.train.check_vllm_render --data val.jsonl --base-url http://localhost:8741 \
        [--model Qwen/Qwen3.5-4B] [--limit 20] [--thinking]

For each example: vLLM's prompt token ids == training/train/chat.py's prompt ids (the
prefix the SFT loss is conditioned on). Exit status 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train import chat  # noqa: E402


def main(argv: Optional[list[str]] = None) -> int:
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base-url", required=True, help="server root, e.g. http://localhost:8741")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args(argv)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    with open(a.data, encoding="utf-8") as fh:
        exs = [json.loads(l) for l in fh if l.strip()]
    exs = [exs[int(i * len(exs) / a.limit)] for i in range(min(a.limit, len(exs)))]
    bad = 0
    for ex in exs:
        body = {"model": a.model, "messages": ex["messages"], "tools": ex["tools"],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": a.thinking}}
        req = urllib.request.Request(a.base_url.rstrip("/") + "/tokenize", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        theirs = json.loads(urllib.request.urlopen(req, timeout=120).read())["tokens"]
        ours = chat.ids(tok, chat.prompt_text(tok, ex["messages"], ex["tools"], a.thinking))
        ok = theirs == ours
        bad += not ok
        if not ok:
            k = next((i for i, (x, y) in enumerate(zip(theirs, ours)) if x != y), min(len(theirs), len(ours)))
            print(f"MISMATCH {ex['id']}: lengths {len(theirs)} vs {len(ours)}, first diff at {k}: "
                  f"vllm {tok.decode(theirs[max(0, k - 20):k + 20])!r} ours {tok.decode(ours[max(0, k - 20):k + 20])!r}")
    print(f"{len(exs) - bad}/{len(exs)} prompts identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
