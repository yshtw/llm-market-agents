#!/usr/bin/env bash
# Serve Qwen3.5-4B with the evaluation flags on ONE idle gpubox GPU, selected by nvidia-smi index.
#   bash training/infra/serve_vllm.sh <gpu_index> [port=8741] [gpu_mem=0.85]
# Refuses to start if the card already has a compute process (shared machine: never
# compete with other users). The card is pinned by UUID because CUDA ordinals differ from
# nvidia-smi indices on this host.
set -euo pipefail
IDX=${1:?gpu index}; PORT=${2:-8741}; MEM=${3:-0.85}
ROOT=/tmp/bazaar
UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$IDX" '$1==i{print $2}')
[ -n "$UUID" ] || { echo "no GPU with index $IDX" >&2; exit 2; }
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$UUID"; then
  echo "GPU $IDX ($UUID) is busy; not starting" >&2; exit 3
fi
export HF_HOME=$ROOT/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
echo "serving on GPU $IDX $UUID port $PORT"
# Prefix caching is on by default for development runs (same outputs, far less prefill);
# set VLLM_EXTRA_ARGS= (empty) for a run with exactly the evaluation flags.
export PATH="$ROOT/venv_serve/bin:$PATH"   # flashinfer JIT-builds kernels with this env's ninja
exec "$ROOT/venv_serve/bin/vllm" serve Qwen/Qwen3.5-4B --host localhost --port "$PORT" --enable-lora \
  --max-lora-rank 64 --max-loras 8 --max-cpu-loras 64 --gpu-memory-utilization "$MEM" \
  --max-model-len 64000 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --language-model-only --reasoning-parser qwen3 --max-num-seqs 64 ${VLLM_EXTRA_ARGS---enable-prefix-caching}
