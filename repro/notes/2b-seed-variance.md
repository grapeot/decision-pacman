# 2b: Seed variance of distillation forgetting

Question: pacman-gpu-mine and pacman-gpu-author (same data, hyperparameters and GPU type) differed
by 0.13 on JevBench and 0.33 in policy pair rank. Trainer implementation effect or seed variance?

## Setup

- Both trainers gained seed arguments whose defaults reproduce the original runs:
  `pt/train.py --seed (3407) --data-seed (0)`, `training/train.py --init-seed (3407) --data-seed (0)`.
- New runs: (init seed, data seed) = (1, 1) and (2, 2) for each trainer, on data/sft_v1, 1 epoch,
  batch 32 (`pt/train.py` with `--micro-batch 8`). With the default-seed runs: 3 runs per trainer.
- Training: RunPod RTX 4090, environment from repro/results/gpu_env.txt (causal_conv1d not installed,
  as in 1d-3). Seed 1 ran on one pod; its GPU then failed with "CUDA unknown error" that survived a
  restart, so seed 2 ran on a fresh pod. Step-0 accuracy on the new pod was 0.2935 vs 0.2945
  (2 of 2000 near-tie rows; cross-machine numerics).
- Export: pt/merge_lora.py, llama.cpp convert_hf_to_gguf.py Q8_0, repro/scripts/import_gguf.sh,
  Ollama 0.40.3. Evaluation on a MacBook Air M2.
- Cost: about $2.4 of RTX 4090 time.

## Results

| trainer | seed | val acc | JevBench | easy | original | hard | policy pair rank | margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| author | default | 0.525 | 0.48 | 0.65 | 0.40 | 0.46 | 0.485 | +0.0005 |
| author | 1 | 0.5365 | 0.60 | 0.96 | 0.53 | 0.45 | 0.850 | +0.0195 |
| author | 2 | 0.510 | 0.49 | 0.71 | 0.42 | 0.42 | 0.630 | +0.0037 |
| mine | default | 0.520 | 0.61 | 0.96 | 0.60 | 0.41 | 0.820 | +0.0191 |
| mine | 1 | 0.5285 | 0.60 | 0.96 | 0.53 | 0.43 | 0.820 | +0.0183 |
| mine | 2 | 0.523 | 0.55 | 0.81 | 0.42 | 0.51 | 0.670 | +0.0043 |
| base | - | - | 0.66 | 0.96 | 0.68 | 0.45 | 0.935 | +0.154 |

val acc: final step, first 2000 rows of data/sft_v1 val (SE about 1.1 pts).
Every student is below base on policy accuracy (McNemar p <= 6e-4).

Weight-space cosine similarity of delta W = 2.0 * B @ A over all 186 modules
(repro/scripts/compare_adapters.py):

| | author-d | author-1 | author-2 | mine-d | mine-1 | mine-2 |
| --- | --- | --- | --- | --- | --- | --- |
| author-d | 1 | 0.009 | 0.009 | 0.396 | 0.009 | 0.010 |
| author-1 | | 1 | 0.009 | 0.008 | 0.423 | 0.010 |
| author-2 | | | 1 | 0.008 | 0.006 | 0.416 |
| mine-d | | | | 1 | 0.008 | 0.008 |
| mine-1 | | | | | 1 | 0.008 |
| mine-2 | | | | | | 1 |

Norms of delta W: 4.36 to 4.74.

## Findings

1. Pre-registered decision rule: the trainers interleave on both JevBench and pair rank, so seed
   variance dominates. A trainer effect, if any, is smaller than run-to-run spread and not
   detectable with 3 runs each.
2. On-task behavior converges, off-task behavior does not. Final val acc spans 2.7 pts across the 6
   runs (within noise); JevBench spans 0.48-0.61 and pair rank 0.485-0.850. This is
   underspecification: the loss constrains the letter outputs on Pac-Man prompts and leaves general
   ability free to land anywhere.
3. JevBench and policy pair rank rank the 6 runs almost identically (same top 3, same bottom 2), so
   the amount of forgetting is a real property of each run, not measurement noise.
4. Same seed means the same LoRA initialization in both trainers: same-seed pairs have cosine
   0.40-0.42, different seeds about 0.01 (nearly orthogonal). This holds for the default seeds too,
   so the default-seed pair was seed-matched.
5. Same initialization and same data order still diverge: same-seed pairs share only ~40% of their
   update direction, and the default-seed pair ended far apart in general ability (JevBench 0.48 vs
   0.61). Small numeric differences (Unsloth fused kernels vs plain PyTorch) are amplified over 988
   steps. Two of three seed-matched pairs had similar outcomes.
6. Weight similarity is not behavioral similarity: runs with nearly orthogonal updates can match on
   every measure. Compare models by outputs, not weights.

## Consequences for Stage 2

- Use one trainer (pt/train.py) for every comparison.
- At least 5 seeds per condition; report mean and sd, plus seed-matched paired differences.
  With JevBench sd about 0.06 between seeds, 5 vs 5 gives an SE of about 0.038 on a difference.
- Open question: is pt/train.py bitwise deterministic for a fixed seed on one GPU? Rerun seed 1 once
  before relying on seed-matched pairs.

## Reproduce

    # GPU pod, repo root
    bash repro/scripts/seed_runs.sh
    # Mac, per adapter
    python pt/merge_lora.py runs/<run>/adapter tmp/merged_<run>
    python ~/code/llama.cpp/convert_hf_to_gguf.py tmp/merged_<run> --outtype q8_0 --outfile runs/<run>/<model>-q8_0.gguf
    zsh repro/scripts/import_gguf.sh <model> runs/<run>/<model>-q8_0.gguf
    python3 scripts/eval_general_decisions.py --out runs/jevbench_<model>.jsonl <model>
    python3 geneval/eval_items.py --items geneval/items/policy.jsonl --out runs/geneval_policy_<model>.jsonl <model>
    python3 geneval/analyze.py --ref runs/geneval_policy_qwen35-0.8b-base.jsonl runs/geneval_policy_pacman-gpu-*.jsonl
    python repro/scripts/compare_adapters.py <name>=runs/<run>/adapter ...