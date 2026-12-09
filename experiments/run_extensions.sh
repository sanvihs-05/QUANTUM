#!/usr/bin/env bash
# Everything that does not need new Aer simulations:
#  1. new datasets (bank, german): main 8-qubit runs and the 6-qubit noise-matched exact/shot runs
#  2. fraud evaluated at its natural 0.17% rate (trained at 5%)
#  3. the closest-prior-work MKL rules and the trained embedding (QEK) added to finished runs
#  4. Aer x1 runs: add the MKL rules (from cache) and QEK (new Aer circuits)
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
C="-m experiments.classification --features select --seeds 0 1 2 3 4"
NEW="mkl_cent mkl_sdp mkl_proj qek"
for ds in bank german; do
  NT=1000; [ $ds = german ] && NT=400
  $PY $C --dataset $ds --qubits 8 --n-train 400 --n-test $NT --mode exact
  $PY $C --dataset $ds --qubits 8 --n-train 400 --n-test $NT --mode shots --shots 1024
  $PY $C --dataset $ds --qubits 8 --n-train 400 --n-test $NT --mode shots --shots 256
  $PY $C --dataset $ds --qubits 6 --n-train 200 --n-test 400 --mode exact
  $PY $C --dataset $ds --qubits 6 --n-train 200 --n-test 400 --mode shots --shots 1024
done
for mode in exact shots; do
  $PY $C --dataset fraud --qubits 8 --n-train 400 --n-test 40000 --test-prevalence 0.00172 --mode $mode --shots 1024
done
for ds in credit fraud; do
  for mode in exact "shots --shots 1024" "shots --shots 256"; do
    $PY $C --dataset $ds --qubits 8 --n-train 400 --n-test 1000 --mode $mode --add-methods $NEW
  done
  for n in 1000 2000; do $PY $C --dataset $ds --qubits 8 --n-train $n --n-test 1000 --mode exact --add-methods $NEW; done
done
S10="--seeds 0 1 2 3 4 5 6 7 8 9"
$PY $C --dataset credit --qubits 6 --n-train 200 --n-test 400 --mode exact $S10 --add-methods $NEW
$PY $C --dataset credit --qubits 6 --n-train 200 --n-test 400 --mode shots --shots 1024 $S10 --add-methods $NEW
$PY $C --dataset fraud --qubits 6 --n-train 200 --n-test 400 --mode exact --add-methods $NEW
$PY $C --dataset fraud --qubits 6 --n-train 200 --n-test 400 --mode shots --shots 1024 --add-methods $NEW
for prev in 0.02 0.10; do for mode in exact shots; do
  $PY $C --dataset fraud --qubits 8 --n-train 600 --n-test 2000 --fraud-prevalence $prev --mode $mode --shots 1024 \
      --tag fraud_q8_select_${mode}_prev${prev}_n600 --add-methods $NEW
done; done
$PY $C --dataset credit --qubits 6 --n-train 200 --n-test 400 --mode aer --shots 1024 $S10 --add-methods $NEW
$PY $C --dataset fraud --qubits 6 --n-train 200 --n-test 400 --mode aer --shots 1024 --add-methods $NEW
