#!/usr/bin/env bash
# Every final step after the freeze, in order. Run from the project folder with Git Bash:
#   bash scripts_v3/final_tests.sh SMALL_RUN LARGE_RUN        (names without seed, as in frozen.json)
# Each step writes logs/v3/final_<step>.log and stops the script on a non-zero exit. Rerun to resume: the
# feature, score and prediction steps skip finished work, and finished evaluations are not repeated.
# The scripts themselves refuse test images unless docs_v3/FROZEN.md and the code are committed and unchanged.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
SMALL=$1
LARGE=$2
RUNS="${SMALL}_s2522 ${SMALL}_s11 ${SMALL}_s77 ${LARGE}_s2522 ${LARGE}_s11 ${LARGE}_s77"
mkdir -p logs/v3

step() {   # step NAME command...
  local name=$1; shift
  echo "$(date '+%d-%m %H:%M:%S') start $name" | tee -a logs/v3/final_steps.log
  "$@" > "logs/v3/final_$name.log" 2> "logs/v3/final_$name.log.err"
  local code=$?
  echo "$(date '+%d-%m %H:%M:%S') $name exit $code" | tee -a logs/v3/final_steps.log
  if [ $code -ne 0 ]; then echo "STOPPED at $name"; exit $code; fi
}

both() {   # two steps at the same time; both must succeed
  step "$1" $2 & local a=$!
  step "$3" $4 & local b=$!
  wait $a; local ca=$?
  wait $b; local cb=$?
  if [ $ca -ne 0 ] || [ $cb -ne 0 ]; then echo "STOPPED"; exit 1; fi
}

for SET in new old; do
  ITEMS=data/v3/test_$SET.parquet
  both "extract_${SET}_smoke" "$PY -u scripts_v3/extract.py --items $ITEMS --store test_${SET}_448 --limit 20 --threads 8 --batch 4" \
       "score_${SET}_smoke" "$PY -u scripts_v3/score_others.py --items $ITEMS --name $SET --limit 20 --threads 6"
  both "extract_$SET" "$PY -u scripts_v3/extract.py --items $ITEMS --store test_${SET}_448 --threads 12 --batch 4" \
       "score_$SET" "$PY -u scripts_v3/score_others.py --items $ITEMS --name $SET --threads 10"
  step "predict_$SET" $PY -u scripts_v3/predict.py --items $ITEMS --store test_${SET}_448 --name $SET --runs $RUNS
  if [ ! -d outputs/v3/final_$SET ]; then
    step "evaluate_$SET" $PY -u scripts_v3/evaluate.py --set $SET
  fi
  step "report_$SET" $PY -u scripts_v3/report.py --set $SET
done
if [ ! -f outputs/v3/whitebox/final_new.csv ]; then
  step attack_new $PY -u scripts_v3/whitebox.py --split new --runs ${SMALL}_s2522 ${LARGE}_s2522 --edits 30 \
       --eps 2 8 --steps 10 --threads 15 --name final_new
fi
echo "$(date '+%d-%m %H:%M:%S') ALL FINAL STEPS DONE" | tee -a logs/v3/final_steps.log
