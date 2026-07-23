#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"

cd "$ROOT"
export PYTHONHASHSEED=0

section() {
  printf '\n\n========================================================================\n'
  printf '[%s/5] %s\n' "$1" "$2"
  printf '========================================================================\n\n'
}

section 1 "Train the conditional classifier on four reference snapshots"
"$PYTHON" classifier/train_classifier.py train-eval \
  --evidence-file data/evidence/reference_fit/20260706_120012/evidence_snapshot.jsonl \
  --evidence-file data/evidence/reference_fit/20260710_114725/evidence_snapshot.jsonl \
  --evidence-file data/evidence/reference_fit/20260710_115553/evidence_snapshot.jsonl \
  --evidence-file data/evidence/reference_fit/20260710_134135/evidence_snapshot.jsonl \
  --output-dir reproduced/classifier/training

export METERPRINT_CLASSIFIER_MODEL="$ROOT/reproduced/classifier/training/model.json"

section 2 "Replay the reference split"
"$PYTHON" evaluate_model_detective_exp_accuracy.py \
  --stage classifier \
  --evidence-file data/evidence/reference_eval/evidence_snapshot.jsonl \
  --run-dir reproduced/classifier/reference/full

section 3 "Replay the held-out split"
"$PYTHON" evaluate_model_detective_exp_accuracy.py \
  --stage classifier \
  --eval-set heldout \
  --evidence-file data/evidence/heldout_eval/evidence_snapshot.jsonl \
  --run-dir reproduced/classifier/heldout/full

section 4 "Run leave-one-evidence-out ablations"
EVIDENCE_FILE=data/evidence/reference_eval/evidence_snapshot.jsonl \
  bash run_exclude_ablation.sh
EVAL_SET=heldout \
  EVIDENCE_FILE=data/evidence/heldout_eval/evidence_snapshot.jsonl \
  bash run_exclude_ablation.sh

section 5 "Verify reproduced metrics"
"$PYTHON" tools/verify_reproduction.py
