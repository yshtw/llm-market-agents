#!/bin/sh
# v0 distillation datasets from the live jobs: the oracle's turns against the real reference
# agents, each seat rendered with the persona of the θ it played (POSIX sh, repo root).
#   sh training/data/build_live_v0.sh [JOBS_DIR] [OUT_DIR]
# Needs render_meta.json in every job folder (python -m training.data.backfill_meta).
# Writes OUT_DIR/seller_v0 and OUT_DIR/buyer_v0 (train.jsonl, val.jsonl, parts.txt); the
# per-part datasets and their stats.json stay in OUT_DIR/parts/.
#   --max-per-market caps the examples of one market over all selected seats (random, seeded).
set -eu
JOBS=${1:-$HOME/bazaar_runs/jobs}
OUT=${2:-$HOME/bazaar_runs/datasets}
TOK=${TOKENIZER:-Qwen/Qwen3.5-4B}
mkdir -p "$OUT/parts"

part() {   # part NAME AGENTS CAP JOB_ID...
    name=$1; agents=$2; cap=$3; shift 3
    dirs=""
    for j in "$@"; do dirs="$dirs $(ls -d "$JOBS"/"$(printf %04d "$j")"_*)"; done
    # shellcheck disable=SC2086
    python -m training.data.render $dirs --out "$OUT/parts/$name" --agents "$agents" \
        --max-per-market "$cap" --tokenizer "$TOK" --max-tokens 32768 --val-frac 0.1 \
        > "$OUT/parts/$name.log" 2>&1 || { tail -n 20 "$OUT/parts/$name.log"; exit 1; }
    echo "$name: $(wc -l < "$OUT/parts/$name/train.jsonl") train, $(wc -l < "$OUT/parts/$name/val.jsonl") val"
}

join() {   # join DATASET PART...
    ds=$1; shift
    mkdir -p "$OUT/$ds"
    : > "$OUT/$ds/train.jsonl"; : > "$OUT/$ds/val.jsonl"; : > "$OUT/$ds/parts.txt"
    for p in "$@"; do
        cat "$OUT/parts/$p/train.jsonl" >> "$OUT/$ds/train.jsonl"
        cat "$OUT/parts/$p/val.jsonl" >> "$OUT/$ds/val.jsonl"
        echo "$p" >> "$OUT/$ds/parts.txt"
    done
    echo "$ds: $(wc -l < "$OUT/$ds/train.jsonl") train, $(wc -l < "$OUT/$ds/val.jsonl") val"
}

# Seller. Default θ in the seller leagues (7 item sets); the price ladder (opening price
# 75-105 % of buyer value, no undercutting) so the persona's opening-price line varies.
part s_default oracle_seller 18 9 14 15 26 30 33 35
part s_ladder  os_f075,os_f085,os_f095,os_f105 24 16 20
join seller_v0 s_default s_ladder

# Buyer. Current default (tie_band 0.5, crowd 0.5): `ob_tie05_c05` in the probes and
# `oracle_buyer` from job 29 on. Variants that scored within noise of it: tie-break and
# crowd settings and the searched θ. The old default (tie_band 1.0) and the ask variants
# scored worse and are left out.
part b_default_probe  ob_tie05_c05 10 21 23 24 25 27 28 31
part b_default_league oracle_buyer 10 29 32 34
part b_tie   ob_tie0_c1,ob_tie02,ob_search4 9 21 23 24
part b_crowd ob_tie05_c1,ob_tie05_c2,ob_tie05_c4,ob_tie05_c8,ob_tie03_c05,ob_tie03_c2 9 28 31
join buyer_v0 b_default_probe b_default_league b_tie b_crowd
echo BUILD_DONE
