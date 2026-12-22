#!/bin/bash
set -eu
cd "$(dirname "$0")"
while pgrep -f '^.venv-qwen3/bin/python -u scale_train.py large$' >/dev/null; do
    sleep 15
done
if ! .venv/bin/python -c 'import json; assert "test/downstream" in json.load(open("stages/scale/large/results.json"))["heldout"]' 2>/dev/null; then
    /usr/bin/time -l .venv-qwen3/bin/python -u scale_train.py large >>stages/scale/large.log 2>&1
fi
.venv-qwen3/bin/python scale_report.py
