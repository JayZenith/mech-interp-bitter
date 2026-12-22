#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
for s in train dev; do "$py" -u offline_papers.py "$s" >"offline-papers/$s-capture.log" 2>&1; done
for m in paper text; do "$py" -u offline_sft.py train "$m" >"offline-papers/$m-sft.log" 2>&1; done
"$py" offline_sft.py freeze
"$py" -u offline_papers.py test >offline-papers/test-capture.log 2>&1
INTERPRETER_TARGET=heldout "$py" -u offline_papers.py transfer >offline-papers/transfer-capture.log 2>&1
for m in paper text; do "$py" offline_sft.py test "$m" >"offline-papers/$m-test.log" 2>&1; done
"$py" offline_metrics.py
