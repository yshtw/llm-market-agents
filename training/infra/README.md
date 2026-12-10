# GPU box infrastructure

Tools for running market-agent experiments on the shared lab GPU server (`ssh gpubox`).
The local repo is the source of truth; the box has a copy in `~/bazaar` and a local-disk
workspace in `/tmp/bazaar/` (venv, HF cache).

| file | what |
|---|---|
| `gpu_setup.sh` | build the venv, fetch the base model and the reference LoRAs (idempotent) |
| `serve_vllm.sh` | serve the base model with the reference serving flags on one card (used by the queue) |
| `gpuq.py` | the job queue: `submit`, `daemon`, `status`, `logs`, `cancel`, `retry`, `list`, `stop-daemon` |
| `run_with_models.sh` | inside a `--needs vllm` job: run a `--config` script against the job's own server |
| `q` | local wrapper: runs `gpuq.py` on the box over ssh (`q up`, `q down`, `q status`, ...) |
| `sync.sh` | `push` the repo to the box, `pull` finished job folders back |
| `test_gpuq.py` | unit tests (`cd training/infra && python3 -m unittest test_gpuq`) |

## Daily workflow

```bash
training/infra/sync.sh push --dry-run          # look first
training/infra/sync.sh push
training/infra/q up                            # daemon in tmux session bazaar_gpuq (once)
training/infra/q status

# a game run on its own vLLM server (one card, a free port from 8741 up)
training/infra/q submit --name econ_p1 --needs vllm -- \
  bash training/infra/run_with_models.sh python run_economy.py --phase 1 --config configs/economy.yaml

# a training run on one card (env: venv on PATH, HF_HOME, NCCL_P2P/IB_DISABLE=1, card pinned by UUID)
training/infra/q submit --name lora_a --needs gpu -- python path/to/train.py --your-args

# run B only after A finished with exit 0 (A failed or cancelled => B is cancelled)
training/infra/q submit --name eval_a --needs vllm --after 7 -- bash training/infra/run_with_models.sh ...

training/infra/q logs 7 -n 100        # stdout.log; --vllm for the server log, --supervisor for ours
training/infra/q cancel 7             # stops the command and its server, waits for the card release
training/infra/q retry 7 8            # re-queue finished jobs (old logs kept as *.attemptN.log)
training/infra/sync.sh pull           # finished job folders -> results/gpubox/ (files > 50 MB skipped; --all)
training/infra/q down                 # stop the daemon; running jobs keep running
```

`q` quotes every argument for the remote shell, so the job command reaches the box as typed.
Commands run in `~/bazaar` (or `--cwd`) with the venv's `bin/` first on `PATH`, so
`python` is the venv python. Options: `--needs vllm|gpu|none` (default `gpu`), `--gpus K`
(default 1; vllm jobs use exactly one card), `--min-mem-gb G` (default 20), `--after ID ...`.

## How a vLLM job sees its server

The job gets `GPUQ_PORT`, `VLLM_BASE_URL=http://localhost:<port>/v1` and `MODELS_YAML`, a copy
of `configs/models.yaml` in the job folder whose `base_url`s and `serving.*.port` point at
that port (`serving.*.gpus: [0]`). The game scripts read the model registry from their run
config (`models:`), so wrap them with `run_with_models.sh`: it copies the `--config` file
into the job folder as `run_config.yaml` with `models: $MODELS_YAML` and
`output_dir: <job folder>/results`, then runs the command with that config. Always give
`--config` explicitly. For `--resume RUN_DIR`, it sets `models:` in `RUN_DIR/config.yaml` in
place (the original is kept as `config.yaml.pre_gpuq`). Never pass `--launch-vllm`: the job
already has a server (the wrapper refuses it). `parallel_markets` / `max_workers` in the run
config decide how hard one job drives its server.

## State on the box: `~/bazaar_runs/`

- `jobs/<id>_<name>/`: `job.json` (state, timestamps, cards, port, pids, exit code, history),
  `stdout.log`, `vllm.log`, `supervisor.log`, `models.yaml`, `run_config.yaml`, `results/`.
  States: queued -> starting -> running -> done | failed | cancelled (starting -> queued
  only if the card got busy before anything was launched).
- `daemon.json`, `daemon.log`: the daemon's identity and its decisions.
- `reserved`: optional, one GPU index or UUID per line; the daemon leaves those cards alone
  (use it while running something by hand, e.g. `echo 1 >> ~/bazaar_runs/reserved`).

The daemon (every 20 s) only decides what starts where; each started job has its own
detached supervisor that starts vLLM, runs the command and cleans up. Restarting the daemon
therefore never touches running jobs: it re-adopts them, and if a supervisor died it stops
that job's leftover processes and marks it failed. A job that was started is never
re-launched automatically; use `retry`.

## Safety rules (shared machine)

- A card is used only if its name contains 3090, 4090 or A5000 (never the 11 GB 2080 Ti),
  it has no compute process, uses < 300 MiB, is not held by one of our jobs and is not in
  `reserved`. The supervisor checks the card again right before launching and goes back to
  the queue if someone took it.
- Cards are pinned by UUID (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid>`);
  `--needs none` jobs get `CUDA_VISIBLE_DEVICES=` (no GPU).
- Only processes we started are ever signalled: each runs in its own session, and a process
  group is signalled only after checking its leader is still the recorded process (pid +
  start time) and only while its members belong to us. Nothing is killed by name
  (never use `pkill -f` on this box: it can match your own ssh command).
- After a job, its server is stopped (TERM, 60 s, KILL) and the card must show no process
  and < 300 MiB again; if not, `job.json` `release` says who still holds it.
- One daemon at a time (lock + pidfile). `--allow-name` exists only for tests.
- `sync.sh push` never sends `.env` and never deletes the reference weights downloaded on the box.

## Limitations

- One vLLM replica per job, on one card. A port is chosen free just before vLLM starts; if
  something grabs it in between, the job fails fast (`retry` it).
- If a foreign job grabs the card while our vLLM is loading, the load fails and the job is
  marked failed (not re-queued).
- `--after` cancels dependents of a failed job; after `retry` of the failed job, retry the
  dependents too.
