#!/bin/sh
# milestone 2 buyer DAgger round 2: g4 labels on the states `_v4` itself reached (Phase-3 league
# public / 611 and reference-field 512), aggregated with the full round-1 set `buyer_g4`.
#   sh training/data/build_buyer_g4_r2.sh [NAME=buyer_g4r2] [JOB_ID...=130 131 132]
set -eu
NAME=${1:-buyer_g4r2}; [ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- 130 131 132
JOBS=${JOBS:-$HOME/bazaar_runs/jobs}
OUT=${OUT:-$HOME/bazaar_runs/datasets}
TOK=${TOKENIZER:-Qwen/Qwen3.5-4B}
dirs=""
for j in "$@"; do dirs="$dirs $(ls -d "$JOBS"/"$(printf %04d "$j")"_*)"; done
# shellcheck disable=SC2086
python -m training.data.dagger $dirs --role buyer --theta-json '{"expect_frac": 1.0}' \
    --agents _v4_buyer_p1,_v4_buyer_p2 --out "$OUT/parts/g4_r2" --max-per-market 20 \
    --tokenizer "$TOK" --max-tokens 32768 --val-frac 0.1 > "$OUT/parts/g4_r2.log" 2>&1 \
    || { tail -n 30 "$OUT/parts/g4_r2.log"; exit 1; }
mkdir -p "$OUT/$NAME"
cat "$OUT/buyer_g4/train.jsonl" "$OUT/parts/g4_r2/train.jsonl" \
    | python3 -c "import random,sys;r=sys.stdin.readlines();random.Random(0).shuffle(r);sys.stdout.writelines(r)" \
    > "$OUT/$NAME/train.jsonl"
cat "$OUT/buyer_g4/val.jsonl" "$OUT/parts/g4_r2/val.jsonl" > "$OUT/$NAME/val.jsonl"
printf 'buyer_g4\ng4_r2 (jobs %s)\n' "$*" > "$OUT/$NAME/parts.txt"
echo "g4_r2: $(wc -l < "$OUT/parts/g4_r2/train.jsonl") train"
echo "$NAME: $(wc -l < "$OUT/$NAME/train.jsonl") train, $(wc -l < "$OUT/$NAME/val.jsonl") val"
echo BUILD_DONE
