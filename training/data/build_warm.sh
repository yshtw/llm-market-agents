#!/bin/sh
# Warm-start DAgger dataset: every relabelled turn of the new round plus a seeded random
# share of the previous round's training set (replay); val = new val + the old val.
#   sh training/data/build_warm.sh NAME NEW_PART BASE_DS [FRAC=0.5] [SEED=0]
#   e.g. sh training/data/build_warm.sh buyer_w1 dagger_buyer_v1 buyer_v0
set -eu
NAME=$1; NEW=$2; BASE=$3; FRAC=${4:-0.5}; SEED=${5:-0}
OUT=${OUT:-$HOME/bazaar_runs/datasets}
mkdir -p "$OUT/$NAME"
python3 - "$OUT/parts/$NEW/train.jsonl" "$OUT/$BASE/train.jsonl" "$OUT/$NAME/train.jsonl" "$FRAC" "$SEED" <<'EOF'
import random, sys
new, base, out, frac, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
a = open(new).readlines(); b = open(base).readlines()
keep = random.Random(seed).sample(b, round(len(b) * frac))
rows = a + keep
random.Random(seed + 1).shuffle(rows)
open(out, "w").writelines(rows)
print(f"train: {len(a)} new + {len(keep)}/{len(b)} replayed = {len(rows)}")
EOF
cat "$OUT/parts/$NEW/val.jsonl" "$OUT/$BASE/val.jsonl" > "$OUT/$NAME/val.jsonl"
printf 'new %s\nreplay %s x %s (seed %s)\n' "$NEW" "$BASE" "$FRAC" "$SEED" > "$OUT/$NAME/parts.txt"
echo "$NAME: $(wc -l < "$OUT/$NAME/train.jsonl") train, $(wc -l < "$OUT/$NAME/val.jsonl") val"
echo BUILD_DONE
