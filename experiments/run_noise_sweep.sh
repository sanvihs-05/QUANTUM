#!/usr/bin/env bash
# Harsher hardware noise (all error rates x3, T1/T2 / 3), same splits as run_aer.sh.
# Used on its own and, together with the x1 runs, for zero-noise extrapolation (qfin/zne.py).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
for ds in ${DATASETS:-credit fraud}; do
  $PY -m experiments.classification --dataset $ds --qubits 6 --features select --mode aer --shots 1024 \
      --n-train 200 --n-test 400 --seeds 0 1 2 3 4 --p1 9e-4 --p2 2.4e-2 --readout 4.5e-2 --t1 50 --t2 33.3 \
      --tag ${ds}_q6_select_aerx3_s1024_n200
done
