# Reproducing the agents

Everything below runs inside a checkout of the market simulator (the `adlmarket` package,
not included here) with this repository's `training/` and `agents/` folders copied in.
All data comes from playing that simulator: there is no external API and no teacher LLM.
The teacher is the scripted oracle in `training/oracle/`.

## Environment

- **Models.** Base model `Qwen/Qwen3.5-4B` from Hugging Face, plus the simulator's reference
  LoRAs, which are used as opponents in the leagues. `training/infra/gpu_setup.sh` fetches both.
- **Python environments.** Two Python 3.12 environments, built by `training/infra/gpu_setup.sh`.
  Our GPU box has NVIDIA driver 535, too old for the default CUDA 13 wheels.
  - `venv`, for training and the game harness: `torch==2.11.0+cu126`, `transformers==5.22.1`,
    `peft==0.21.2`, plus `training/requirements-train.txt`.
  - `venv_serve`, for serving: `vllm==0.25.1+cu129` from wheels.vllm.ai.
    `training/infra/serve_vllm.sh` serves the base model with LoRAs.
- **Optional fast kernels.** `flash-linear-attention` and `causal-conv1d==1.5.2` turn on the
  fast Gated DeltaNet path of Qwen3.5, which saves both time and memory.
  `training/infra/build_causal_conv1d.sh` builds them for sm_86 / sm_89.
- **Hardware.** One 24 GB card per run: an RTX 3090 or RTX A5000, with peak memory of
  21–23.5 GB on 24k-token examples, in bf16, at ~1.3–1.4k tokens/s.
  - Final seller: one run of 18.4 h.
  - Final buyer: 5 chained runs, 10.4 + 8.7 + 17.3 + 14.5 + 29.9 = 80.8 h.
  - Data costs more than training: each live league of 10 markets, with the LLM opponents
    on vLLM, takes 3.5–6 GPU-hours.

## Training settings

- **Code.** `training/train/sft.py` is a custom loop that puts the loss on the target turn only.
  `training/train/sft_job.sh` wraps it: train, then a format check, then an offline eval.
  `training/train/export.py` copies an adapter into an agent folder.
- **LoRA.** r 32, alpha 64, dropout 0.05, on every attention, linear-attention and MLP
  projection of the 32 language-model layers (no vision, embeddings or lm_head).
- **Batching.** bf16, cosine schedule, `max_len` 24,576 tokens, one example per micro-batch,
  grad_accum 16, thinking off.
- **Schedules.**
  - From scratch: lr 1e-4, warmup 5 %, 2–3 epochs.
  - Warm start (`init_adapter`): lr 4e-5, warmup 10 %, 1 epoch.
  - Last buyer stage (`sft_buyer_v6.yaml`): lr 6e-5, 2 epochs.
- **Checkpoint selection.** The checkpoint with the lowest validation loss is kept.

## A. Rebuild the two adapters from the published datasets

The datasets are on Hugging Face as
[`ysh1257/bazaar-distill-data`](https://huggingface.co/datasets/ysh1257/bazaar-distill-data):
6 datasets with SHA-256 checksums. `train.sh` runs all 6 SFTs. We checked that it gives each
one exactly the config of the original run, key for key.

```bash
bash training/infra/gpu_setup.sh       # envs, base model, reference LoRAs
sh training/infra/build_causal_conv1d.sh  # optional speed-up
sh training/download.sh                # datasets -> ~/bazaar_repro/datasets (checksums verified)
sh training/train.sh                   # ~100 GPU-h; STAGES="b4 b5" resumes a partial chain
```

Outputs:
- each stage's best adapter goes to `$OUT_ROOT/<stage>/sft/best`;
- the final adapters are copied into `agents/final/{seller,buyer}/checkpoint/`.

How close the rebuild comes to the original is in [`RESULTS.md`](RESULTS.md#reproducibility).

## B. Regenerate the datasets from scratch
We ran every step through a small GPU queue (`training/infra/q`, `gpuq.py`); each job
writes to `~/bazaar_runs/jobs/<id>_<name>/`, datasets go to
`~/bazaar_runs/datasets/`. Below `L` stands for
`bash training/infra/run_with_models.sh python -m training.sim.run_sim`, and job numbers
are the ids the later steps refer to (`ls -d jobs/<id>_*`).

```bash
bash training/infra/gpu_setup.sh                    # envs, base model, reference LoRAs
sh training/infra/build_causal_conv1d.sh              # optional speed-up
# 1. live leagues with the oracle (the v0 data); id: command
#  9: L --config training/configs/g0_league_p1.yaml
# 14: L --config training/configs/g0_league_p1_c12.yaml --random-items 101
# 15: L --config training/configs/g0_league_p1_c12.yaml --random-items 202 --resample-prices
# 16: L --config training/configs/probe_p1_price.yaml
# 20: L --config training/configs/probe_p1_price.yaml --random-items 401 --seeds 2
# 21/23/24: L --config training/configs/probe_p2_tie.yaml --random-items 501/502/503 --seeds 2
# 25/27: L --config training/configs/probe_p2_league_tie.yaml --random-items 504/505 --seeds 2
# 26/30/33/35: L --config training/configs/g0_league_p1_c12.yaml --random-items 405/406/407/408 --seeds 2
# 28: L --config training/configs/probe_p2_crowd.yaml --random-items 506 --seeds 2
# 31: L --config training/configs/probe_p2_crowd2.yaml --random-items 508 --seeds 2
# 29/32/34: L --config training/configs/g0_league_p2_c10.yaml --random-items 507/509/510 --seeds 2
python -m training.data.backfill_meta ~/bazaar_runs/jobs/*   # θ of every oracle seat
sh training/data/build_live_v0.sh                     # -> datasets/seller_v0, buyer_v0
# 2. SFT v0
DATA=~/bazaar_runs/datasets/seller_v0 SFT_ARGS="--set epochs=2 --set grad_accum=8 --set eval_limit=80" sh training/train/sft_job.sh   # job 38
DATA=~/bazaar_runs/datasets/buyer_v0  SFT_ARGS="--set epochs=2 --set grad_accum=8 --set eval_limit=80" sh training/train/sft_job.sh   # job 39
python -m training.train.export jobs/0038_*/run/sft/best --agent _v0 --role seller --force
python -m training.train.export jobs/0039_*/run/sft/best --agent _v0 --role buyer --force
# 3. v0 in live leagues (DAgger round 1 states)
# 40/44: L --config training/configs/eval_p1_v0.yaml --random-items 411/412 --seeds 2
# 41/45/49: L --config training/configs/eval_p2_v0.yaml --random-items 511/512/513 --seeds 2
# 4. seller final = seller v1 (from scratch on v0 data + DAgger round 1)
sh training/data/build_dagger.sh seller_v1 seller _v0_seller_p1 seller_v0 40 44
DATA=~/bazaar_runs/datasets/seller_v1 sh training/train/sft_job.sh                 # job 47
# 5. buyer stage 2 = w1 (warm start from buyer v0 on DAgger round 1 + 50 % replay)
sh training/data/build_dagger.sh buyer_v1 buyer _v0_buyer_p1,_v0_buyer_p2 buyer_v0 41 45 49
sh training/data/build_warm.sh buyer_w1 dagger_buyer_v1 buyer_v0                     # 0.5, seed 0
DATA=~/bazaar_runs/datasets/buyer_w1 CFG=training/configs/sft_warm.yaml \
  SFT_ARGS="--set init_adapter=$HOME/bazaar_runs/jobs/0039_sft_buyer_v0/run/sft/best" \
  sh training/train/sft_job.sh                                                        # job 71
python -m training.train.export jobs/0071_*/run/sft/best --agent _v1 --role buyer --force
# 6. buyer stage 3 = agg (DAgger round 2 on w1's states)
# 74/75/76: L --config training/configs/eval_p2_v1.yaml --random-items 511/512/513 --seeds 2
sh training/data/build_dagger.sh buyer_v2 buyer _v1_buyer_p1,_v1_buyer_p2 buyer_w1 74 75 76
# buyer_agg = shuffle(seed 0) of buyer_v1/train + parts/dagger_buyer_v2/train; val concatenated (job 88)
DATA=.../buyer_agg CFG=training/configs/sft_warm.yaml SFT_ARGS="--set init_adapter=<job 71>/run/sft/best" sh training/train/sft_job.sh   # job 89
# 7. buyer stage 4 = g4 (relabel every buyer state with the g4 teacher; source job ids in the script)
sh training/data/build_buyer_g4.sh buyer_g4                                          # job 111
DATA=.../buyer_g4 CFG=training/configs/sft_warm.yaml SFT_ARGS="--set init_adapter=<job 89>/run/sft/best" sh training/train/sft_job.sh    # job 112
# 8. buyer stage 5 = _v6 (3 teachers per state; source job ids in buyer_v6_modes.yaml)
python -m training.data.modes build-dataset --config training/configs/buyer_v6_modes.yaml --out .../buyer_v6b   # job 157
DATA=.../buyer_v6b CFG=training/configs/sft_buyer_v6.yaml EVAL_N=150 SFT_ARGS="--set init_adapter=<job 112>/run/sft/best" sh training/train/sft_job.sh   # job 158
```

The leagues in steps 6-8 are listed by job id. Each job's exact command is in
`<job>/job.json`, and its config is in `<job>/run_config.yaml`.

Each SFT writes `<job>/run/sft/best/` (adapter with the lowest val loss),
`train_log.jsonl`, `export_check.txt` and `eval_sft.json`.

## Notes

- Live leagues are seeded per market, but vLLM sampling of the LLM opponents is not
  bit-exact. Regenerated datasets therefore match ours in size and distribution, not byte
  for byte; part A uses the exact files.
- Tests: `python -m pytest training/tests training/infra/test_gpuq.py`.
