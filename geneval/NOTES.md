# geneval: generated general-decision benchmark

## Why

JevBench has 194 usable items (under 4,000 request chars), and its groups are paraphrase pairs,
so it can only resolve differences of roughly 0.1. Stage 2 needs to detect forgetting differences
of a few points, so we generate a larger benchmark in JevBench's item format with labels computed
by code. Scoring reuses `score_item` and `summarize` from `scripts/eval_general_decisions.py`
unchanged, so requests and scoring match JevBench exactly.

## Policy family (v1)

- Generator: `python3 geneval/gen_policy.py --pairs 200 --seed 1`
- Output: `geneval/items/policy.jsonl`, 400 items,
  sha256 `03de19099391eba3f8af6cf245c1d56fc910ca480ec36af57a4702adb6e65ed6`
- Same instructions and criteria text as JevBench policy items.
- 8 domains. Each item has 1-3 required conditions (some numeric), 0-2 prohibitions and
  0-2 irrelevant distractor sentences.
- Contrast pairs: a permitted version and a copy with exactly one change that forbids the action.
  Changes: a condition stated as unmet (81 pairs), a condition left out (71), a prohibition that
  applies (48). Labels are balanced, 200 yes / 200 no.
- `meta.change` describes the pair. Per-change accuracy is only meaningful on the "no" item.
- Numeric boundary values count as met (e.g. bought 30 days ago under "within 30 days").
- Spot check: the first 3 pairs were read and verified by hand.

## Metrics (`geneval/analyze.py`)

- acc: argmax accuracy, as in JevBench, with a 95% cluster-bootstrap CI
  (2,000 resamples of whole pairs; items in a pair are not independent).
- yes rate, accuracy on yes items and on no items, no-item accuracy by change type.
- pair acc: fraction of pairs with both items correct. A constant answer scores 0.
- pair rank: fraction of pairs where P(yes) on the yes item exceeds P(yes) on the no item.
  Threshold-free, so answer bias cannot inflate it. Chance is 0.5; SE is about 0.035 at 200 pairs.
- margin: mean within-pair difference in P(yes).
- Paired comparison against the base model: accuracy difference with a paired cluster-bootstrap
  CI, and an exact McNemar test.

P(yes) is recovered from the records as `p_correct` on yes items and `1 - p_correct` on no items.

## Results (2026-12-14, MacBook Air M2, Ollama 0.40.3)

| model | acc [95% CI] | yes rate | pair acc | pair rank | margin | P(yes) sd | JevBench all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen35-0.8b-base | 0.637 [0.608, 0.667] | 0.853 | 0.275 | 0.935 | +0.154 | 0.145 | 0.66 |
| pacman-0.8b-qwen | 0.532 [0.512, 0.555] | 0.907 | 0.080 | 0.800 | +0.052 | 0.080 | 0.52 |
| pacman-v1-mlx | 0.500 [0.500, 0.500] | 1.000 | 0.000 | 0.790 | +0.016 | 0.026 | 0.56 |
| pacman-q1-mlx | 0.500 [0.500, 0.500] | 1.000 | 0.000 | 0.775 | +0.016 | 0.033 | 0.56 |
| pacman-gpu-mine | 0.525 [0.510, 0.540] | 0.975 | 0.050 | 0.820 | +0.019 | 0.028 | 0.61 |
| pacman-gpu-author | 0.510 [0.495, 0.527] | 0.455 | 0.040 | 0.485 | +0.0005 | 0.045 | 0.48 |

Every student is below the base model in accuracy: differences -0.105 to -0.138, all 95% CIs
exclude 0, McNemar p <= 6e-4.

JevBench by tier (194 items):

| model | easy | original | hard | all | p_corr |
| --- | --- | --- | --- | --- | --- |
| qwen35-0.8b-base | 0.96 | 0.68 | 0.45 | 0.66 | 0.58 |
| pacman-gpu-mine | 0.96 | 0.60 | 0.41 | 0.61 | 0.37 |
| pacman-gpu-author | 0.65 | 0.40 | 0.46 | 0.48 | 0.35 |

## Findings

1. The base model discriminates well but is biased toward yes. Pair rank is 0.935, yet 85% of
   answers are yes and no-item accuracy is 0.285. It is weakest when a required condition is
   simply not mentioned (no-item accuracy 0.099): P(yes) drops, but rarely below 0.5.
2. For four of five students, accuracy overstates forgetting. Within-pair ranking is largely kept
   (pair rank 0.78-0.82), but the margin shrinks 3-10x and P(yes) collapses into a narrow band
   above 0.5, so almost every argmax is yes. This is mostly a calibration collapse, with a real
   but smaller loss of discrimination.
3. pacman-gpu-author lost discrimination. Pair rank is 0.485 and margin is ~0. Its P(yes) does
   vary (sd 0.045, 351 distinct values), just not with the label, so this is not a constant-output
   export bug. JevBench agrees: easy-tier accuracy falls from 0.96 to 0.65, which no other
   student shows.
4. pacman-gpu-mine and pacman-gpu-author used the same data, hyperparameters and GPU type, and
   behave almost identically in the game (oracle agreement 52.3% vs 52.9%), but their general
   ability differs by 0.13 on JevBench and 0.33 in pair rank. Only one run per trainer exists,
   so the trainer effect cannot yet be separated from seed variance.

## Hypotheses (not tested)

- The training loss only constrains the A-D letter logits on Pac-Man prompts, so yes/no logits
  drift freely; this could explain both the margin compression and the large run-to-run spread.

## Consequences for Stage 2

- Report accuracy and pair rank for every model. An accuracy gain without a pair-rank gain is a
  bias shift, not a capability gain.
- Measure seed variance of the baseline before comparing methods: 3 seeds for each trainer.
- Every method compared in Stage 2 gets at least 3 training seeds.
- Remaining families: ordinal, adequacy and extraction (generated); intent and routing (public
  datasets, license check first).

## Reproduce

    python3 geneval/gen_policy.py --pairs 200 --seed 1 --out geneval/items/policy.jsonl
    python3 geneval/eval_items.py --items geneval/items/policy.jsonl \
        --out runs/geneval_policy_<model>.jsonl <model>
    python3 geneval/analyze.py --ref runs/geneval_policy_qwen35-0.8b-base.jsonl \
        runs/geneval_policy_*.jsonl