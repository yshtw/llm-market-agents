#!/bin/sh
# Rebuild both final LoRAs from the base model (run from the repo root, after download.sh).
#   seller v1 : 1 cold SFT                                         (~18 GPU-h on a 24 GB card)
#   buyer _v6 : 5-stage DAgger chain, each stage warm-starts the previous best adapter
#               (~81 GPU-h; a single cold SFT on the last stage's data is ~$13/market worse
#               in Phase 3, see docs/RESULTS.md, so all stages are needed)
# Each stage is training/train/sft_job.sh with the settings the original job used
# (job ids in brackets). Outputs: $OUT_ROOT/<stage>/sft/best; set STAGES to run a subset,
# e.g. STAGES="b4 b5" resumes the chain from a finished b3.
# At the end the adapters are copied into agents/$SID/{seller,buyer}/checkpoint (personas are kept).
set -eu
DATA_ROOT=${DATA_ROOT:-$HOME/bazaar_repro/datasets}
OUT_ROOT=${OUT_ROOT:-$HOME/bazaar_repro/runs}
STAGES=${STAGES:-"seller b1 b2 b3 b4 b5"}
SID=${SID:-final}
WARM=training/configs/sft_warm.yaml

run() {  # run <stage> <dataset> <config> <eval_n> [sft overrides...]
    st=$1 data=$2 cfg=$3 n=$4; shift 4
    case " $STAGES " in *" $st "*) ;; *) echo "skip $st"; return 0;; esac
    if [ -f "$OUT_ROOT/$st/sft/best/adapter_model.safetensors" ]; then echo "done $st"; return 0; fi
    echo "=== $st: $data ($cfg) $*"
    OUT="$OUT_ROOT/$st" DATA="$DATA_ROOT/$data" CFG="$cfg" EVAL_N="$n" SFT_ARGS="$*" \
        sh training/train/sft_job.sh
}
best() { echo "$OUT_ROOT/$1/sft/best"; }

run seller seller_v1 training/configs/sft_default.yaml 100                       # [47]
run b1 buyer_v0  training/configs/sft_default.yaml 100 \
    --set epochs=2 --set grad_accum=8 --set eval_limit=80                         # [39] cold
run b2 buyer_w1  $WARM 100 --set init_adapter=$(best b1)                          # [71]
run b3 buyer_agg $WARM 100 --set init_adapter=$(best b2)                          # [89]
run b4 buyer_g4  $WARM 100 --set init_adapter=$(best b3)                          # [112]
run b5 buyer_v6b training/configs/sft_buyer_v6.yaml 150 --set init_adapter=$(best b4)  # [158]

for pair in seller:seller buyer:b5; do
    role=${pair%%:*} st=${pair#*:}
    [ -f "$(best $st)/adapter_model.safetensors" ] || continue
    python -m training.train.export "$(best $st)" --agent "$SID" --role "$role" --force
done
echo TRAIN_DONE
