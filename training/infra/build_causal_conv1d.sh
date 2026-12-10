#!/bin/sh
# Build causal-conv1d (the GatedDeltaNet short-conv kernel) into the training extras
# folder on local disk. Without it transformers falls back to a slow PyTorch conv.
# Run on gpubox:  training/infra/q submit --name build_cc1d --needs none -- sh training/infra/build_causal_conv1d.sh
set -eu
W=/tmp/bazaar
PY=$W/venv/bin/python
EXTRAS=${TRAIN_EXTRAS:-$W/train_extras}
BUILD=$W/build_cc1d
mkdir -p "$BUILD"
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
# build deps into a throwaway folder next to the venv's torch (no build isolation: needs that torch)
"$UV" pip install --python "$PY" --target "$BUILD/deps" setuptools wheel ninja packaging
export PYTHONPATH="$BUILD/deps${PYTHONPATH:+:$PYTHONPATH}" PATH="$BUILD/deps/bin:$PATH"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4} TORCH_CUDA_ARCH_LIST="8.6;8.9"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16
"$UV" pip install --python "$PY" --target "$EXTRAS" --no-build-isolation --no-deps \
    --cache-dir "$W/uv_cache" "causal-conv1d==1.5.2"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "built; run the GPU check on a card"; exit 0; }
PYTHONPATH="$EXTRAS" "$PY" - <<'EOF'
import torch
from causal_conv1d import causal_conv1d_fn
from causal_conv1d.causal_conv1d_interface import causal_conv1d_ref
x = torch.randn(2, 64, 300, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
a = causal_conv1d_fn(x, w, None, activation="silu"); b = causal_conv1d_ref(x, w, None, activation="silu")
print("max abs diff", (a.float() - b.float()).abs().max().item())
a.sum().backward()
print("CC1D_OK", torch.cuda.get_device_name())
EOF
