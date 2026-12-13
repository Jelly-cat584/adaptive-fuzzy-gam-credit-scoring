#!/bin/bash
cd "$(dirname "$0")"
for ds in australian lending chinese default gmsc; do
  echo "=== $ds $(date) ==="
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "D:/vision_comda/python.exe" src/run_experiments.py --datasets $ds --jobs 8 --out main_$ds
done
echo DONE
