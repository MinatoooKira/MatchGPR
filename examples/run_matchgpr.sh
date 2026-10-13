#!/usr/bin/env bash
# Portable CPU worker. Prepare data/environment beforehand; no scheduler/network calls.
set -euo pipefail

: "${MATCHGPR_ROOT:?set the absolute frozen source directory}"
: "${MATCHGPR_RUN_ROOT:?set the absolute run directory with local_data inputs}"
: "${MATCHGPR_PYTHON:?set the absolute executable path of the prepared Python environment}"
: "${MATCHGPR_SPLIT_MODE:?set random_mutation or held_out_position}"
: "${MATCHGPR_SEED:?set an explicitly chosen nonnegative seed}"

for directory in "$MATCHGPR_ROOT" "$MATCHGPR_RUN_ROOT"; do
  if [[ "$directory" != /* || ! -d "$directory" ]]; then
    printf '%s\n' "Source/run paths must be existing absolute directories" >&2
    exit 2
  fi
done
if [[ "$MATCHGPR_PYTHON" != /* || ! -x "$MATCHGPR_PYTHON" ]]; then
  printf '%s\n' "MATCHGPR_PYTHON must be an absolute executable path" >&2
  exit 2
fi
case "$MATCHGPR_SPLIT_MODE" in
  random_mutation|held_out_position) ;;
  *) printf '%s\n' "Unknown split mode" >&2; exit 2 ;;
esac
if [[ ! "$MATCHGPR_SEED" =~ ^[0-9]+$ ]]; then
  printf '%s\n' "MATCHGPR_SEED must be a nonnegative integer" >&2
  exit 2
fi
for input in train_readouts.npz query_readouts.npz train_labels.csv; do
  if [[ ! -f "$MATCHGPR_RUN_ROOT/local_data/$input" ]]; then
    printf 'Missing input: %s\n' "$MATCHGPR_RUN_ROOT/local_data/$input" >&2
    exit 2
  fi
done
# Refuse even partially existing outputs before starting any expensive step.
for output in local_data/train_features.npz local_data/query_features.npz models/my_assay_v131 outputs/query_predictions.csv; do
  if [[ -e "$MATCHGPR_RUN_ROOT/$output" || -L "$MATCHGPR_RUN_ROOT/$output" ]]; then
    printf 'Refusing existing output: %s\n' "$MATCHGPR_RUN_ROOT/$output" >&2
    exit 2
  fi
done

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd "$MATCHGPR_ROOT"
"$MATCHGPR_PYTHON" -m matchgpr verify
"$MATCHGPR_PYTHON" -m matchgpr featurize \
  --raw "$MATCHGPR_RUN_ROOT/local_data/train_readouts.npz" \
  --output "$MATCHGPR_RUN_ROOT/local_data/train_features.npz"
"$MATCHGPR_PYTHON" -m matchgpr featurize \
  --raw "$MATCHGPR_RUN_ROOT/local_data/query_readouts.npz" \
  --output "$MATCHGPR_RUN_ROOT/local_data/query_features.npz"
"$MATCHGPR_PYTHON" -m matchgpr train \
  --features "$MATCHGPR_RUN_ROOT/local_data/train_features.npz" \
  --labels "$MATCHGPR_RUN_ROOT/local_data/train_labels.csv" \
  --split-mode "$MATCHGPR_SPLIT_MODE" --seed "$MATCHGPR_SEED" \
  --output "$MATCHGPR_RUN_ROOT/models/my_assay_v131"
"$MATCHGPR_PYTHON" -m matchgpr predict \
  --model "$MATCHGPR_RUN_ROOT/models/my_assay_v131" \
  --features "$MATCHGPR_RUN_ROOT/local_data/query_features.npz" \
  --output "$MATCHGPR_RUN_ROOT/outputs/query_predictions.csv"
