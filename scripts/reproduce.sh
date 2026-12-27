#!/usr/bin/env bash
# Train and evaluate LCDiff on HAI, SWaT and WaDI with seeds 0, 1, 2 (expects data/<dataset>/ from preprocess.py).
set -euo pipefail
cd "$(dirname "$0")/.."
for ds in hai swat wadi; do
  for seed in 0 1 2; do
    python train.py --config configs/$ds.yaml --seed $seed
  done
  python evaluate.py --config configs/$ds.yaml --runs runs/${ds}_s0 runs/${ds}_s1 runs/${ds}_s2 | tee runs/${ds}_results.txt
done
