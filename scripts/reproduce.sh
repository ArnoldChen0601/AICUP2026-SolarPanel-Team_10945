#!/usr/bin/env bash
# Rebuild the final submission file: extract the data, fetch the pretrained weights, train the models and predict.
#   bash scripts/reproduce.sh [WORK_DIR]   default <SOLARPANEL_OUTPUT or repo/outputs>/reproduce
# The submission file is written to <SOLARPANEL_OUTPUT or repo/outputs>/submission.json; WORK_DIR holds the models,
# the predictions and run_report.json.
# Needs the official ZIPs in inputs/official/ (docs/reproduction.md). The same WORK_DIR reuses its finished models; a
# fresh one takes about 6.4 h on an RTX 4090, with a memory peak of about 21 GB including the file cache. Optional
# environment: PYTHON, SOLARPANEL_OUTPUT, SOLARPANEL_PRETRAINED (default repo/inputs/pretrained), TMPDIR (at most 75
# characters).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
# One absolute output root for the work folder, the Ultralytics cache and the submission file; the pipeline reads the same
# variable. An empty value counts as unset; a relative one is taken from the caller's directory, before the cd below.
if [ -n "${SOLARPANEL_OUTPUT:-}" ]; then
    case "$SOLARPANEL_OUTPUT" in /*) ;; *) SOLARPANEL_OUTPUT="$PWD/$SOLARPANEL_OUTPUT" ;; esac
    export SOLARPANEL_OUTPUT
else
    unset SOLARPANEL_OUTPUT
fi
WORK="${1:-${SOLARPANEL_OUTPUT:-$ROOT/outputs}/reproduce}"
# A relative WORK_DIR is taken from the caller's directory, before the cd below.
case "$WORK" in /*) ;; *) WORK="$PWD/$WORK" ;; esac
export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$TMPDIR"
export PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
# With more BLAS threads the expectation-propagation solve of falsecolor/unified_estimator.py converges differently.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
cd "$ROOT"

echo "[1/4] prepare data"
"$PY" -B scripts/prepare_data.py
echo "[2/4] pretrained weights"
"$PY" -B scripts/download_weights.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # no network is needed from here on
echo "[3/4] pipeline -> $WORK"
"$PY" -B -m solarpanel.pipeline --work "$WORK"
echo "[4/4] result"
OUT="${SOLARPANEL_OUTPUT:-$ROOT/outputs}/submission.json"   # must equal pipeline.SUBMISSION_FILE
if [ ! -f "$OUT" ]; then echo "no submission file at $OUT" >&2; exit 1; fi
echo "submission: $OUT"
sha256sum "$OUT"
EXPECTED=48b20d541f9c7bff0957aad3533abfd97e7e932720aff41bca6c82fdd4bec686
if [ "$(sha256sum "$OUT" | cut -d' ' -f1)" = "$EXPECTED" ]; then
    echo "identical to the final submission file"
else
    echo "differs from the final submission file (expected $EXPECTED)"
fi
