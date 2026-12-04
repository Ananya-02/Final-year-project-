#!/bin/bash
# R4 (post-hoc test of the frozen v3): every step in order, each one resumes. Logs in logs/v4/r4_*.log.
#   bash scripts_v4/run_r4.sh
set -eo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
mkdir -p logs/v4
step() { echo "=== $1 $(date '+%F %T')" | tee -a logs/v4/r4_steps.log; }
step extract
$PY scripts_v4/extract.py --items data/v4/posthoc_v3/r4_items.parquet --store posthoc_v3_r4 --posthoc-v3 >> logs/v4/r4_extract.log 2>&1
step v3
$PY scripts_v4/r4_base_protocol.py v3 >> logs/v4/r4_v3.log 2>&1
step others
$PY scripts_v4/r4_base_protocol.py others >> logs/v4/r4_others.log 2>&1
step report
$PY scripts_v4/r4_base_protocol.py report >> logs/v4/r4_report.log 2>&1
step "DONE all"
