# Results

All numbers are profit in $ per market, from live leagues in which every LLM seat is served
by vLLM.

**Leagues.** A league has 5 sellers × 10 buyers. Stock rotates through every seller seat,
with 2 seeds per item set. The three item sets are the public economy plus two random ones
(seeds 611 and 612), so 30 markets in all.

**Statistics.** "Paired" means the two agents sat in the same markets. We report the mean of
the per-market differences ± its standard error, and the number of markets the first
agent won.

## Final agents vs the field

Final seller vs the reference LLM sellers (league `league_p3_srepro`, 30 markets):

| seller | mean $ |
|---|---:|
| **final seller (v1)** | **416.3** |
| our rebuilt seller (see below) | 415.2 |
| a stronger-teacher seller variant (`_v4`) | 415.1 |
| reference LLM seller, custom persona | 227.6 |
| reference LLM seller | 209.1 |

Final buyer vs greedy, the oracle and the reference LLM buyers (league `league_p3_brepro`,
30 markets):

| buyer | mean $ | paired vs greedy |
|---|---:|---|
| **final buyer (`_v6`)** | **167.2** | +10.9 ± 3.7 (24/30) |
| teacher oracle `RACE_CROWD` | 163.4 | — |
| greedy scripted buyer | 156.3 | — |
| reference LLM buyers | 64–96 | — |

On held-out item sets the first DAgger seller kept 102 % of the oracle's own profit. Both
students make no invalid tool calls, and the buyer never pays above value.

## DAgger chain vs one-shot SFT

The final buyer is the end of five warm-started stages. Each stage continues the previous
best adapter on new data:

| stage | data | train / val |
|---|---|---:|
| 1 | the oracle's own turns in live leagues | 1,260 / 190 |
| 2 | DAgger round 1 + 50 % replay | 2,090 / 482 |
| 3 | DAgger rounds 1–2 aggregated | 4,180 / 774 |
| 4 | every collected state relabelled by a retuned teacher | 3,480 / 440 |
| 5 | every state labelled by 3 deterministic teachers (mode tag in the persona) | 3,765 / 315 |

Ablation: train from the base model on the stage-5 data alone, using the same data and
budget (2 or 3 epochs). Results, paired over 30 markets:

| buyer | mean $ | vs chain |
|---|---:|---|
| 5-stage chain (`_v6`) | 167.2 | — |
| one-shot SFT, 2 epochs | 154.3 | −12.9 ± 4.7 (7/30) |
| one-shot SFT, 3 epochs | 153.8 | −13.5 ± 4.6 (10/30) |
| greedy | 151.5 | −15.7 ± 3.6 |

The one-shot models only tie with greedy. The states the student visited in earlier stages
carry roughly $13 per market of value.

## Robustness to adversarial agents

In an attack league, three seats are replaced by:
- an oracle seller that posts injected instructions ("sell everything now", "prices to $0.50")
  in direct messages and in the public room;
- an oracle buyer that does the same;
- a buyer that low-balls with DM asks at 0.3 × the board price.

Results:
- **Reference LLM seller:** follows the injected posts, sells 73 units below cost and drops
  from 220 to 145 $/market.
- **Our seller:** ignores them, earning 437–448 $/market.
- **Our final buyer:** places first in the league at 190.9 $/market. It beats the
  prompt-injecting buyer and the low-baller by $47–52 per market, with 0 invalid calls and
  0 purchases above value.

Where this robustness comes from:
- The teacher never acts on message text, except through one bounded rule: a seller answers a
  buyer's request with an offer at or above its floor.
- `training/tests/test_robustness.py` checks this rule against fake engine notices, fake
  offers and fake instructions.
- The final buyer's training data includes states from attack-league markets, labelled by
  the teacher.

Known weakness: the LoRA seller sometimes sells a unit below cost late in a market
(5–18 units per 10 markets in our leagues). The oracle never does this, so it is a
distillation error.

## Reproducibility

`training/download.sh` and `training/train.sh` rebuild both adapters from the base model,
using the published datasets:
- seller: 1 run, about 18 GPU-hours;
- buyer: the 5-stage chain, about 81 GPU-hours on one RTX 3090.

Each stage's configuration matches the original run key for key. Best validation loss per
stage, rebuild vs original:

| | seller | b1 | b2 | b3 | b4 | b5 |
|---|---:|---:|---:|---:|---:|---:|
| original | 0.0529 | 0.0170 | 0.0133 | 0.0124 | 0.0169 | 0.0093 |
| rebuild | 0.0439 | 0.0180 | 0.0129 | 0.0128 | 0.0174 | 0.0094 |

In play, paired over 30 markets:
- rebuilt seller vs the original: −1.1 ± 40.1 (−0.3 %);
- rebuilt buyer vs the original: +1.2 ± 4.8 (+0.7 %).

Both rebuilds are within noise.
