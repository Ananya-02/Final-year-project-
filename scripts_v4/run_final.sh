#!/usr/bin/env bash
# Plan A, after the changes are judged (scripts_v4/run_plan_a.py starts this): freeze v4, then the fresh test once.
#   bash scripts_v4/run_final.sh        (rerun to resume: each step skips finished work)
# Steps go to logs/v4/final_steps.log, each step's output to logs/v4/final_<step>.log. Any failure stops it.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
mkdir -p logs/v4

step() {   # step NAME command...
  local name=$1; shift
  echo "=== start $name $(date '+%F %T')" | tee -a logs/v4/final_steps.log
  "$@" >> "logs/v4/final_$name.log" 2>&1
  local code=$?
  echo "=== $name exit $code $(date '+%F %T')" | tee -a logs/v4/final_steps.log
  if [ $code -ne 0 ]; then echo "STOPPED at $name" | tee -a logs/v4/final_steps.log; exit $code; fi
}

both() {   # two steps at the same time; both must succeed
  step "$1" $2 & local a=$!
  step "$3" $4 & local b=$!
  wait $a; local ca=$?
  wait $b; local cb=$?
  if [ $ca -ne 0 ] || [ $cb -ne 0 ]; then echo "STOPPED" | tee -a logs/v4/final_steps.log; exit 1; fi
}

if [ ! -f configs_v4/frozen_v4.json ]; then
  step freeze $PY -u scripts_v4/freeze_v4.py
fi
ITEMS=data/v4/test_fresh.parquet
both extract_smoke "$PY -u scripts_v4/extract.py --items $ITEMS --store fresh_448_smoke --limit 20 --device cpu --threads 8 --batch 4" \
     others_smoke "$PY -u scripts_v4/final_fresh.py others --limit 20 --threads 6"
both extract "$PY -u scripts_v4/extract.py --items $ITEMS --store fresh_448 --device cpu --threads 10 --batch 4" \
     others "$PY -u scripts_v4/final_fresh.py others --threads 5"
step predict $PY -u scripts_v4/final_fresh.py predict
if [ ! -d outputs/v4/final_fresh ]; then
  step evaluate $PY -u scripts_v4/final_fresh.py evaluate
fi
echo "=== ALL FINAL STEPS DONE $(date '+%F %T')" | tee -a logs/v4/final_steps.log
