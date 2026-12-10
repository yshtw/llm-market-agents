#!/bin/sh
# milestone 2 buyer dataset: every buyer state we have (student LoRA seats and oracle seats, reference field
# and Phase-3 leagues) relabelled by the g4 teacher (default θ + expect_frac 1.0, jobs 109/110),
# so no example carries the default θ's budget reservation (POSIX sh, repo root).
#   sh training/data/build_buyer_g4.sh [NAME=buyer_g4]
# Writes $OUT/parts/g4_{p3,ta,oracle}/ and $OUT/NAME (shuffled join, seed 0).
set -eu
NAME=${1:-buyer_g4}
JOBS=${JOBS:-$HOME/bazaar_runs/jobs}
OUT=${OUT:-$HOME/bazaar_runs/datasets}
TOK=${TOKENIZER:-Qwen/Qwen3.5-4B}
TH='{"expect_frac": 1.0}'
mkdir -p "$OUT/parts"

part() {   # part NAME AGENTS CAP JOB_ID...
    name=$1; agents=$2; cap=$3; shift 3
    dirs=""
    for j in "$@"; do dirs="$dirs $(ls -d "$JOBS"/"$(printf %04d "$j")"_*)"; done
    # shellcheck disable=SC2086
    python -m training.data.dagger $dirs --agents "$agents" --role buyer --theta-json "$TH" \
        --out "$OUT/parts/$name" --max-per-market "$cap" --tokenizer "$TOK" \
        --max-tokens 32768 --val-frac 0.1 > "$OUT/parts/$name.log" 2>&1 \
        || { tail -n 30 "$OUT/parts/$name.log"; exit 1; }
    echo "$name: $(wc -l < "$OUT/parts/$name/train.jsonl") train, $(wc -l < "$OUT/parts/$name/val.jsonl") val"
}

# Phase-3 leagues (strong sellers): our LoRA seats (w1, _v3) and _v0.
part g4_p3 final_buyer_p1,_v0_buyer_p1,_v3_buyer_p1 20 94 95 96 99 100 103 106 109
# reference field: LoRA seats of w1 / w2 / _v3 / _vsteer (items 511-513, public).
part g4_ta _v1_buyer_p1,_v1_buyer_p2,_v2_buyer_p1,_v2_buyer_p2,_v3_buyer_p1,_v3_buyer_p2,_vsteer_buyer_p1,_vsteer_buyer_p2,_vsteer_buyer_p3 12 74 75 76 85 86 87 91 92 93 108
# Oracle-played states (the v0 sources and the A/B jobs), labels from g4.
part g4_oracle oracle_buyer,ob_tie05_c05,ob_tie0_c1,ob_tie02,ob_search4,ob_tie03_c05,ob_tie05_c1,ob_tie05_c2,ob_tie1_c1,ob_tie03_c2,ob_tie05_c4,ob_tie05_c8,ob_default,ob_default_b,ob_g4,ob_g4b,ob_impatient,ob_g2 8 21 23 24 25 27 28 29 31 32 34 100 106 109 110

mkdir -p "$OUT/$NAME"
cat "$OUT/parts/g4_p3/train.jsonl" "$OUT/parts/g4_ta/train.jsonl" "$OUT/parts/g4_oracle/train.jsonl" \
    | python3 -c "import random,sys;r=sys.stdin.readlines();random.Random(0).shuffle(r);sys.stdout.writelines(r)" \
    > "$OUT/$NAME/train.jsonl"
cat "$OUT/parts/g4_p3/val.jsonl" "$OUT/parts/g4_ta/val.jsonl" "$OUT/parts/g4_oracle/val.jsonl" > "$OUT/$NAME/val.jsonl"
printf 'g4_p3\ng4_ta\ng4_oracle\ntheta %s\n' "$TH" > "$OUT/$NAME/parts.txt"
echo "$NAME: $(wc -l < "$OUT/$NAME/train.jsonl") train, $(wc -l < "$OUT/$NAME/val.jsonl") val"
echo BUILD_DONE
