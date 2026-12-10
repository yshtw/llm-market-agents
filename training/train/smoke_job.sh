#!/bin/sh
# GPU smoke test of the SFT pipeline, for the job queue (POSIX sh; run from the repo root):
#   training/infra/q submit --name sft_smoke --needs gpu -- sh training/train/smoke_job.sh
# 30-step LoRA SFT (r=32) -> final checks -> offline eval of the adapter, then of the base
# model. Everything goes to $GPUQ_JOB_DIR/smoke (or $1).
set -eu
OUT=${1:-${GPUQ_JOB_DIR:-/tmp}/smoke}
DATA=training/data/datasets/smoke
N=${EVAL_N:-20}
MAXNEW=${EVAL_MAX_NEW:-320}
mkdir -p "$OUT"
# flash-linear-attention kernels (fla + fla-core, installed with `uv pip install --target`
# outside the shared venv): ~1.7x faster and needed to fit 24k-token examples on 24 GB
EXTRAS=${TRAIN_EXTRAS:-/tmp/bazaar/train_extras}
if [ -d "$EXTRAS" ]; then export PYTHONPATH="$EXTRAS${PYTHONPATH:+:$PYTHONPATH}"; fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv | tee "$OUT/gpu.txt"
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'tf', transformers.__version__, 'peft', peft.__version__)"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# extra SFT overrides, e.g. SFT_ARGS="--set max_len=16384"
python -m training.train.sft --config training/configs/sft_smoke.yaml --set "out=$OUT/sft" ${SFT_ARGS:-}
python -m training.train.export "$OUT/sft/adapter" --check-only | tee "$OUT/export_check.txt"
python -m training.train.eval_offline --data "$DATA/val.jsonl" --limit "$N" --adapter "$OUT/sft/adapter" \
    --max-new-tokens "$MAXNEW" --out "$OUT/eval_sft.json" > "$OUT/eval_sft.log" 2>&1
python -m training.train.eval_offline --data "$DATA/val.jsonl" --limit "$N" --max-new-tokens "$MAXNEW" \
    --out "$OUT/eval_base.json" > "$OUT/eval_base.log" 2>&1
echo SMOKE_DONE
