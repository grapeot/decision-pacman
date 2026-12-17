#!/bin/bash
# Seed variance study: train both trainers on data/sft_v1 with (init seed, data seed) = (1, 1) and (2, 2).
# Run on the GPU pod from the repo root, inside tmux:  bash repro/scripts/seed_runs.sh
# Runs one training at a time. A run whose adapter already exists is skipped, so the script can be restarted.
set -e
set -o pipefail
mkdir -p runs

for s in 1 2; do
  out=runs/gpu_author_v1_s$s
  if [ ! -f $out/adapter/adapter_config.json ]; then
    echo "=== author trainer, seed $s"
    python training/train.py --data data/sft_v1 --out $out --init-seed $s --data-seed $s 2>&1 | tee $out.log
  fi
  out=runs/gpu_mine_v1_s$s
  if [ ! -f $out/adapter/adapter_config.json ]; then
    echo "=== my trainer, seed $s"
    python pt/train.py --data data/sft_v1 --out $out --micro-batch 8 --seed $s --data-seed $s 2>&1 | tee $out.log
  fi
done
echo "=== all done"