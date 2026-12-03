#!/bin/bash
# robustness: same frozen code, validation then holdout for each symbol given as arguments
cd "$(dirname "$0")/.."
for s in "$@"; do
  PYTHONUTF8=1 .venv/Scripts/python.exe -I -W ignore vol_ml/run_final.py validation $s > build/vol/val_$s.log 2>&1
  PYTHONUTF8=1 .venv/Scripts/python.exe -I -W ignore vol_ml/run_final.py holdout $s > build/vol/hold_$s.log 2>&1
done
echo done > build/vol/robust_done_$1.flag
