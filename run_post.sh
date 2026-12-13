#!/bin/bash
cd "$(dirname "$0")"
while ! grep -q "^DONE" results/logs/all.log; do sleep 15; done
echo "main done $(date)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "D:/vision_comda/python.exe" src/run_curves.py > results/logs/curves.log 2>&1
echo "curves done $(date)"
for mode in degree lam tauw; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "D:/vision_comda/python.exe" src/run_ablation.py --mode $mode --datasets australian lending chinese default gmsc --seeds 0 1 2 --folds 0 2 --jobs 8 > results/logs/abl_$mode.log 2>&1
  echo "$mode done $(date)"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "D:/vision_comda/python.exe" src/run_ablation.py --mode k --datasets australian chinese default --seeds 0 1 2 --folds 0 2 --jobs 8 > results/logs/abl_k.log 2>&1
echo "k done $(date)"
echo "POST DONE"
