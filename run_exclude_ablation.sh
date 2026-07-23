#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
EVIDENCE_FILE="${EVIDENCE_FILE:-}"
EVAL_SET="${EVAL_SET:-train}"

if [[ -z "$EVIDENCE_FILE" ]]; then
  echo "set EVIDENCE_FILE to an artifact evidence_snapshot.jsonl" >&2
  exit 1
fi

if [[ "$EVAL_SET" == "heldout" ]]; then
  CLASSIFIER_OUTPUT_ROOT="reproduced/classifier/heldout/ablation"
else
  CLASSIFIER_OUTPUT_ROOT="reproduced/classifier/reference/ablation"
fi

EVIDENCES=(
  factual_knowledge
  model_meta
  reasoning_depth
  usage_behavior
  api_behavior
)

for evidence in "${EVIDENCES[@]}"; do
  classifier_run_dir="${CLASSIFIER_OUTPUT_ROOT}/${evidence}"
  rm -rf "$classifier_run_dir"
  printf '\n--- %s: exclude %s ---\n\n' "$EVAL_SET" "$evidence"
  "$PYTHON" evaluate_model_detective_exp_accuracy.py \
    --stage classifier \
    --eval-set "$EVAL_SET" \
    --evidence-file "$EVIDENCE_FILE" \
    --disable-evidence "$evidence" \
    --run-dir "$classifier_run_dir"
done
