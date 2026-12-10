#!/bin/sh
# One LoRA SFT run for the job queue (POSIX sh; run from the repo root):
#   training/infra/q submit --name sft_seller_v0 --needs gpu -- \
#       env DATA=<dataset dir> sh training/train/sft_job.sh
# SFT (training/configs/sft_default.yaml unless CFG is set) -> final checks -> offline
# eval of the best adapter on val.jsonl. Everything goes to $GPUQ_JOB_DIR/run (or $OUT).
#   DATA       dataset folder with train.jsonl / val.jsonl (one role)        [required]
#   CFG        SFT config                         [training/configs/sft_default.yaml]
#   SFT_ARGS   extra overrides, e.g. "--set epochs=2 --set lr=2e-4"
#   EVAL_N     val examples for the offline eval                               [100]
set -eu
: "${DATA:?set DATA to a dataset folder}"
OUT=${OUT:-${GPUQ_JOB_DIR:-/tmp}/run}
CFG=${CFG:-training/configs/sft_default.yaml}
N=${EVAL_N:-100}
MAXNEW=${EVAL_MAX_NEW:-320}
mkdir -p "$OUT"
# flash-linear-attention kernels (installed outside the shared venv): ~1.7x faster and
# needed to fit 24k-token examples on 24 GB
EXTRAS=${TRAIN_EXTRAS:-/tmp/bazaar/train_extras}
if [ -d "$EXTRAS" ]; then export PYTHONPATH="$EXTRAS${PYTHONPATH:+:$PYTHONPATH}"; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv | tee "$OUT/gpu.txt"
cp "$DATA/stats.json" "$OUT/data_stats.json" 2>/dev/null || true
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
python -m training.train.sft --config "$CFG" --train "$DATA/train.jsonl" --val "$DATA/val.jsonl" \
    --set "out=$OUT/sft" ${SFT_ARGS:-}
AD="$OUT/sft/best"; [ -f "$AD/adapter_model.safetensors" ] || AD="$OUT/sft/adapter"
python -m training.train.export "$AD" --check-only | tee "$OUT/export_check.txt"
python -m training.train.eval_offline --data "$DATA/val.jsonl" --limit "$N" --adapter "$AD" \
    --max-new-tokens "$MAXNEW" --out "$OUT/eval_sft.json" > "$OUT/eval_sft.log" 2>&1
tail -n 30 "$OUT/eval_sft.log"
echo SFT_JOB_DONE "$AD"
