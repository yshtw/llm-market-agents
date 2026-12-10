#!/bin/sh
# Put a trained adapter into an eval agent folder, then play a live league with it
# (inside `q submit --needs vllm`, usually `--after <sft job>`; POSIX sh, repo root):
#   sh training/train/eval_job.sh ROLE SFT_JOB_DIR AGENT CONFIG [run_sim args...]
# Adapter: <SFT_JOB_DIR>/run/sft/best if saved, else .../adapter. AGENT = folder under
# agents/ (one folder per adapter version, so runs never share a cached adapter name).
set -eu
ROLE=$1; SFT=$2; AGENT=$3; CFG=$4; shift 4
AD="$SFT/run/sft/best"; [ -f "$AD/adapter_model.safetensors" ] || AD="$SFT/run/sft/adapter"
echo "adapter: $AD"
python -m training.train.export "$AD" --agent "$AGENT" --role "$ROLE"
exec bash training/infra/run_with_models.sh python -m training.sim.run_sim --config "$CFG" "$@"
