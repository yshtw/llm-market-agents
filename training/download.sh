#!/bin/sh
# Fetch everything the LoRA rebuild needs (run from the repo root):
#   - base model Qwen/Qwen3.5-4B (Hugging Face cache),
#   - the 6 SFT datasets (5 buyer stages + seller) from our public HF dataset repo,
#     into $DATA_ROOT/<name>/{train,val}.jsonl.
# The datasets are the exact files our jobs trained on; docs/REPRODUCE.md
# lists the commands that generated them from live leagues.
# Set HF_HOME to a disk with ~10 GB free (the base model is ~8 GB); the same cache is used
# by training. If you set HF_HOME and are logged in elsewhere, also set HF_TOKEN_PATH.
set -eu
HF_DATASET=${HF_DATASET:-ysh1257/bazaar-distill-data}
DATA_ROOT=${DATA_ROOT:-$HOME/bazaar_repro/datasets}
mkdir -p "$DATA_ROOT"
hf download Qwen/Qwen3.5-4B
hf download "$HF_DATASET" --repo-type dataset --local-dir "$DATA_ROOT"
for d in buyer_v0 buyer_w1 buyer_agg buyer_g4 buyer_v6b seller_v1; do
    [ -s "$DATA_ROOT/$d/train.jsonl" ] && [ -s "$DATA_ROOT/$d/val.jsonl" ] || { echo "missing $d" >&2; exit 1; }
done
( cd "$DATA_ROOT" && sha256sum -c SHA256SUMS )
echo DOWNLOAD_DONE "$DATA_ROOT"
