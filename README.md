# LLM Buyer & Seller Agents for a Multi-Agent Market

Two small LLM agents, a **seller** and a **buyer**, that trade in a simulated multi-agent
marketplace against other LLM and scripted agents. Each agent is a rank-32 LoRA on
`Qwen/Qwen3.5-4B`, made by **distilling a hand-written expert strategy (the *oracle*) with
imitation learning and DAgger**.

| | result (simulated leagues, 30 paired markets) |
|---|---|
| Seller | ~2× the profit of the reference LLM sellers (416 vs 209–228 $/market) |
| Buyer | +$10.9 ± 3.7 per market over a strong greedy scripted buyer (wins 24 / 30) |
| DAgger chain vs one-shot SFT | the 5-stage warm-start chain beats a single SFT on the same final data by $13 ± 4.6 / market |
| Robustness | holds up in leagues seeded with prompt-injecting and low-balling adversaries |
| Reproducibility | `download.sh` + `train.sh` rebuild both adapters from the base model within noise (seller −0.3 %, buyer +0.7 %) |

Details and the numbers behind every claim: [`docs/RESULTS.md`](docs/RESULTS.md).

## How it works

```
             ┌──────────── tune θ in simulated / live leagues ───────────┐
             ▼                                                           │
  oracle (scripted strategy, params θ) ── plays live markets ──► trajectories
             │                                                           │
             │ renders each decision exactly as the engine prompts an LLM seat
             ▼                                                           │
  SFT data (system prompt + last 6 turns ─► one tool call) ──► LoRA (student)
                                                                         │
  DAgger: the student plays, the oracle relabels every state it reached ◄┘
```

1. **Oracle** ([`training/oracle/`](training/oracle)). A parameterised policy for each role:
   - seller: opening price by product kind, markdown schedule, cost floor;
   - buyer: reservation price, patience, crowd awareness, low-grade risk, tie-breaking.

   The parameters θ were tuned with grid and paired searches, first in a mock league of
   rule-based stand-ins and then in live leagues against LLM agents served with vLLM.
2. **Prompt-exact rendering** ([`training/data/render.py`](training/data/render.py)).
   Every oracle decision becomes a chat example:
   - the input is the system prompt and the history the engine gives an LLM seat, rebuilt
     byte for byte (tested);
   - the target is a single tool call, and only that turn is supervised.

   The persona text is a deterministic rendering of θ, so the model learns *persona → behaviour*.
3. **SFT** ([`training/train/sft.py`](training/train/sft.py)). A custom LoRA loop: bf16,
   examples up to 24k tokens on one 24 GB GPU, loss on the target turn only, and
   best-on-validation checkpointing.
4. **DAgger** ([`training/data/dagger.py`](training/data/dagger.py)). The student plays live
   markets, the oracle relabels the states the student actually reached, and the adapter is
   warm-started on the aggregated data.
   - The final buyer is a **5-stage chain**.
   - Its last stage distils **three deterministic teacher modes** (`RACE_CROWD`, `RACE_FAST`,
     `QUALITY_SAFE`); a tag on the persona's first line selects the mode.
5. **Evaluation** ([`training/sim/run_sim.py`](training/sim/run_sim.py),
   [`training/analysis/paired_compare.py`](training/analysis/paired_compare.py)). Leagues
   rotate the stock through every seller seat. Candidates are compared **paired, market by
   market**, against the oracle, greedy and adversarial agents.
6. **Infrastructure** ([`training/infra/`](training/infra)). A small GPU job queue with
   dependencies, card pinning by UUID and per-job vLLM servers. It ran ~200 training and
   evaluation jobs on a shared lab server.

## Repository layout

```
agents/final/{seller,buyer}/   final agents: agent.yaml + 3 personas each (LoRA weights not committed)
agents/_v*/                    earlier versions and ablations used in the experiments
training/oracle/               the scripted expert (θ-parameterised seller and buyer)
training/data/                 trajectory -> SFT rendering, DAgger relabelling, persona rendering
training/train/                LoRA SFT, export / format checks, offline eval
training/sim/                  league runner, mock stand-ins, adversaries, θ tuning
training/configs/              every league / tuning / SFT config used
training/infra/                GPU queue, vLLM serving, sync
training/download.sh, train.sh rebuild the final adapters (docs/REPRODUCE.md)
```

## The environment

The market simulator is a third-party environment and **is not included in this
repository**. The code imports it as the `adlmarket` package. This repository contains
only the agents, the oracle, the data pipeline and the training and evaluation code. To run
it, place `training/` and `agents/` inside a checkout of the simulator. Then follow
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

The training data is on Hugging Face:
[`ysh1257/bazaar-distill-data`](https://huggingface.co/datasets/ysh1257/bazaar-distill-data).

## License

MIT for the code in this repository ([`LICENSE`](LICENSE)). The simulator is covered by its
own terms.
