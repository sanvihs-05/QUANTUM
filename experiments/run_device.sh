#!/usr/bin/env bash
# Device-calibrated noise (FakeSherbrooke calibration snapshot, best 6-qubit chain), same splits
# as the generic Aer runs (6 qubits, n_train 200, n_test 400, seeds 0-4), all methods incl. QEK. credit and
# fraud only were planned; fraud was dropped for run time (its noise losses are <= 0.006 even at x3).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
DEV=data/device/fake_sherbrooke_chain6.json
[ -f $DEV ] || $PY -m experiments.device_calibration --backend FakeSherbrooke --qubits 6
for ds in ${DATASETS:-credit}; do
  $PY -m experiments.classification --dataset $ds --qubits 6 --features select --mode aer --shots 1024 \
      --n-train 200 --n-test 400 --seeds 0 1 2 3 4 --device $DEV
done
