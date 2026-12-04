#!/bin/bash
# Gate G2: train the v4 baseline (every switch off) on the GPU features, 2 sizes x 3 seeds, then compare with v3.
#   bash scripts_v4/run_g2.sh        (rerun to resume: finished runs are skipped, a started run resumes)
# Waits up to 2 hours for R4 to finish first, so that the two jobs do not slow each other down.
set -eo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
mkdir -p logs/v4
step() { echo "=== $1 $(date '+%F %T')" | tee -a logs/v4/g2_steps.log; }
step "waiting for R4"
for _ in $(seq 240); do
  grep -q "DONE all" logs/v4/r4_steps.log 2>/dev/null && break
  sleep 30
done
STORE=train_448_gpu
for RUN in g8_640+v2_score_weights g16_2048+v2_score_weights; do
  for SEED in 2522 11 77; do
    NAME=${RUN}_s${SEED}
    if [ -f "outputs/v4/checkpoints/$STORE/$NAME/result.json" ]; then step "skip $NAME (finished)"; continue; fi
    step "train $NAME"
    $PY -u scripts_v4/train.py --run $RUN --seed $SEED --store $STORE >> "logs/v4/train_${STORE}_${NAME}.log" 2>&1
  done
done
step "gate G2"
$PY -u scripts_v4/gate_g2.py --store $STORE >> logs/v4/g2_gate.log 2>&1
step "DONE all"
