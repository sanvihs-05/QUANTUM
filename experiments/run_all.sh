#!/usr/bin/env bash
# Everything, as two parallel chains (keeps memory and disk pressure moderate).
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
mkdir -p results/logs
( bash experiments/run_aer.sh > results/logs/aer_main.log 2>&1
  for ds in credit fraud; do $PY -m experiments.concentration --dataset $ds; done > results/logs/concentration.log 2>&1 ) &
( bash experiments/run_main.sh > results/logs/main.log 2>&1
  $PY -m experiments.qaoa > results/logs/qaoa.log 2>&1 ) &
wait
$PY -m experiments.report > results/logs/report.log 2>&1
