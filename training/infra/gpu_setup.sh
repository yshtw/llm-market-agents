#!/usr/bin/env bash
# Build the two environments on the GPU box's local disk, then fetch the base model and the
# reference LoRAs. Idempotent: rerun after a reboot wipes /tmp.
#   bash training/infra/gpu_setup.sh
# The box runs NVIDIA driver 535, too old for the release stack's default wheels (torch 2.11
# + CUDA 13, driver >= 580), and the vllm wheel on PyPI links libcudart.so.13. So:
#   venv        training + game harness: torch 2.11.0+cu126, transformers, peft (no vllm)
#   venv_serve  serving: the CUDA 12.9 build of vllm 0.25.1 (same vllm version as the evaluation server)
set -euo pipefail
ROOT=/tmp/bazaar
REPO=$HOME/bazaar
UV=$HOME/.local/bin/uv
VLLM_WHEEL=https://wheels.vllm.ai/752a3a504485790a2e8491cacbb35c137339ad34/vllm-0.25.1%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl
mkdir -p "$ROOT/hf" "$ROOT/uv_cache" "$ROOT/logs"
export UV_CACHE_DIR=$ROOT/uv_cache HF_HOME=$ROOT/hf
cd "$REPO"

[ -x "$ROOT/venv/bin/python" ] || "$UV" venv --python 3.12 "$ROOT/venv"
grep -v '^vllm==' requirements.txt > "$ROOT/requirements_train.txt"
VIRTUAL_ENV=$ROOT/venv "$UV" pip install --torch-backend cu126 -r "$ROOT/requirements_train.txt"
echo TRAIN_ENV_OK

[ -x "$ROOT/venv_serve/bin/python" ] || "$UV" venv --python 3.12 "$ROOT/venv_serve"
VIRTUAL_ENV=$ROOT/venv_serve "$UV" pip install --torch-backend cu129 "vllm @ $VLLM_WHEEL"
echo SERVE_ENV_OK

"$ROOT/venv/bin/hf" download Qwen/Qwen3.5-4B --quiet
echo MODEL_OK
"$ROOT/venv/bin/python" scripts/download_ta_loras.py
echo TA_OK
