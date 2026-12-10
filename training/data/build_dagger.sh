#!/bin/sh
# DAgger dataset: the oracle's labels on the states a student seat reached in live jobs,
# joined with a base distillation dataset (POSIX sh, repo root).
#   sh training/data/build_dagger.sh NAME ROLE AGENTS BASE_DS JOB_ID...
#   e.g. sh training/data/build_dagger.sh seller_v1 seller _v0_seller_p1 seller_v0 40 44
# Writes $OUT/parts/dagger_NAME (relabelled turns) and $OUT/NAME (BASE_DS + dagger part).
set -eu
NAME=$1; ROLE=$2; AGENTS=$3; BASE=$4; shift 4
JOBS=${JOBS:-$HOME/bazaar_runs/jobs}
OUT=${OUT:-$HOME/bazaar_runs/datasets}
TOK=${TOKENIZER:-Qwen/Qwen3.5-4B}
dirs=""
for j in "$@"; do dirs="$dirs $(ls -d "$JOBS"/"$(printf %04d "$j")"_*)"; done
mkdir -p "$OUT/parts"
# shellcheck disable=SC2086
python -m training.data.dagger $dirs --agents "$AGENTS" --role "$ROLE" \
    --out "$OUT/parts/dagger_$NAME" --tokenizer "$TOK" --max-tokens 32768 --val-frac 0.1 \
    | tee "$OUT/parts/dagger_$NAME.log"
mkdir -p "$OUT/$NAME"
cat "$OUT/$BASE/train.jsonl" "$OUT/parts/dagger_$NAME/train.jsonl" > "$OUT/$NAME/train.jsonl"
cat "$OUT/$BASE/val.jsonl" "$OUT/parts/dagger_$NAME/val.jsonl" > "$OUT/$NAME/val.jsonl"
printf '%s\ndagger_%s\n' "$BASE" "$NAME" > "$OUT/$NAME/parts.txt"
echo "$NAME: $(wc -l < "$OUT/$NAME/train.jsonl") train, $(wc -l < "$OUT/$NAME/val.jsonl") val"
echo BUILD_DONE
