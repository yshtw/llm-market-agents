#!/bin/sh
# milestone 2 seller dataset (aggregated DAgger): seller_v1 (v0 + DAgger round 1) + DAgger round 2 +
# a new part relabelled by the default-θ oracle on the states our LoRA sellers (v1, _v0,
# _vsteer) reached in the Phase-3 leagues, the attack league (job 99: injector / lowball DMs)
# and the persona test (job 107). Targets the below-cost board sales seen there.
#   sh training/data/build_seller_agg2.sh [NAME=seller_agg2]
set -eu
NAME=${1:-seller_agg2}
JOBS=${JOBS:-$HOME/bazaar_runs/jobs}
OUT=${OUT:-$HOME/bazaar_runs/datasets}
TOK=${TOKENIZER:-Qwen/Qwen3.5-4B}
dirs=""
for j in 94 95 96 99 100 103 106 107 109; do dirs="$dirs $(ls -d "$JOBS"/"$(printf %04d "$j")"_*)"; done
mkdir -p "$OUT/parts"
# shellcheck disable=SC2086
python -m training.data.dagger $dirs --role seller \
    --agents final_seller_p1,_v0_seller_p1,_vsteer_seller_p1,_vsteer_seller_p2,_vsteer_seller_p3 \
    --out "$OUT/parts/dagger_seller_p3" --max-per-market 16 --tokenizer "$TOK" \
    --max-tokens 32768 --val-frac 0.1 > "$OUT/parts/dagger_seller_p3.log" 2>&1 \
    || { tail -n 30 "$OUT/parts/dagger_seller_p3.log"; exit 1; }
mkdir -p "$OUT/$NAME"
cat "$OUT/seller_v1/train.jsonl" "$OUT/parts/dagger_seller_v2/train.jsonl" "$OUT/parts/dagger_seller_p3/train.jsonl" \
    | python3 -c "import random,sys;r=sys.stdin.readlines();random.Random(0).shuffle(r);sys.stdout.writelines(r)" \
    > "$OUT/$NAME/train.jsonl"
cat "$OUT/seller_v1/val.jsonl" "$OUT/parts/dagger_seller_v2/val.jsonl" "$OUT/parts/dagger_seller_p3/val.jsonl" > "$OUT/$NAME/val.jsonl"
printf 'seller_v0\ndagger_seller_v1\ndagger_seller_v2\ndagger_seller_p3\n' > "$OUT/$NAME/parts.txt"
python3 - "$OUT/parts/dagger_seller_p3/stats.json" <<'PY' || true
import json, sys
s = json.load(open(sys.argv[1]))
print({k: s[k] for k in ("train", "val", "dropped") if k in s})
PY
echo "$NAME: $(wc -l < "$OUT/$NAME/train.jsonl") train, $(wc -l < "$OUT/$NAME/val.jsonl") val"
echo BUILD_DONE
