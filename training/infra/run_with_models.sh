#!/usr/bin/env bash
# Inside a `gpuq submit --needs vllm` job: run a script that takes --config (run_economy.py,
# run_market.py, ...) against the job's own vLLM server. The config is copied into the job
# folder with `models:` = $MODELS_YAML (the job's registry, pointing at its port) and
# `output_dir:` = <job folder>/results, so `sync.sh pull` brings the results home.
#   bash training/infra/run_with_models.sh python run_economy.py --phase 1 --config configs/economy.yaml
#   bash training/infra/run_with_models.sh python run_economy.py --resume <run dir>
exec /usr/bin/env python3 "$(dirname "$0")/gpuq.py" with-models -- "$@"
