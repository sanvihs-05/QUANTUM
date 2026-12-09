#!/usr/bin/env bash
# Exact / finite-shot classification runs, in priority order. Each finished seed is saved, so
# the script can be re-run after an interruption and continues where it stopped.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
C="-m experiments.classification --features select --fraud-prevalence 0.05 --seeds 0 1 2 3 4"
for ds in credit fraud; do
  # 1. main table: 8 qubits, 400 train / 1000 test
  $PY $C --dataset $ds --qubits 8 --mode exact
  $PY $C --dataset $ds --qubits 8 --mode shots --shots 1024
  $PY $C --dataset $ds --qubits 8 --mode shots --shots 256
  # 2. noise-matched to the Aer runs: 6 qubits, 200 train / 400 test, same splits
  $PY $C --dataset $ds --qubits 6 --n-train 200 --n-test 400 --mode exact
  $PY $C --dataset $ds --qubits 6 --n-train 200 --n-test 400 --mode shots --shots 1024
done
for ds in credit fraud; do
  # 3. shot sweep at 8 qubits
  for S in 64 4096; do $PY $C --dataset $ds --qubits 8 --mode shots --shots $S; done
  # 4. qubit scaling
  for q in 4 6 10 12; do
    $PY $C --dataset $ds --qubits $q --mode exact
    $PY $C --dataset $ds --qubits $q --mode shots --shots 1024
  done
done
# 5. fraud prevalence stress test (larger samples so the minority class is not tiny)
for prev in 0.02 0.10; do
  for mode in exact shots; do
    $PY -m experiments.classification --features select --seeds 0 1 2 3 4 --dataset fraud --qubits 8 \
        --n-train 600 --n-test 2000 --fraud-prevalence $prev --mode $mode --shots 1024 \
        --tag fraud_q8_select_${mode}_prev${prev}_n600
  done
done
