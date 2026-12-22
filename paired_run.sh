#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
p=.venv/bin/python
d=offline-papers/paired
"$p" -u paired_corpus.py train 500 >"$d/train.log" 2>&1
"$p" -u paired_corpus.py dev 75 >"$d/dev.log" 2>&1
for m in paper prompt logits; do "$p" -u paired_fit.py fit "$m" >"$d/fit-$m.log" 2>&1; done
"$p" -u paired_corpus.py test 100 >"$d/test.log" 2>&1
INTERPRETER_TARGET=heldout "$p" -u paired_corpus.py transfer 100 >"$d/transfer.log" 2>&1
for m in paper prompt logits; do
 for s in test transfer; do "$p" paired_fit.py evaluate "$m" --split "$s" >"$d/eval-$m-$s.log" 2>&1; done
done
