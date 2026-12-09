#!/usr/bin/env bash
# Hardware-noise (Aer density-matrix) runs. ~2-3 hours on a 12-core laptop.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=.venv/bin/python
for ds in credit fraud; do
  $PY -m experiments.classification --dataset $ds --qubits 6 --features select --mode aer --shots 1024 \
      --fraud-prevalence 0.05 --n-train 200 --n-test 400 --seeds 0 1 2 3 4
done
