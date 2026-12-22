#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=.venv/bin/python
"$py" continued.py >continued.log 2>&1
"$py" probe_baseline.py >encoder-probe.log 2>&1
"$py" live.py dev >live-dev.log 2>&1
"$py" freeze.py
INTERPRETER_TARGET=heldout "$py" ledger.py test >transfer-ledger.log 2>&1
INTERPRETER_TARGET=heldout "$py" status.py test >transfer-status.log 2>&1
"$py" ledger.py test >ledger-test.log 2>&1
"$py" status.py test >status-test.log 2>&1
"$py" evaluate.py >evaluate.log 2>&1
"$py" live.py test >live-test.log 2>&1
if INTERPRETER_TARGET=heldout "$py" transfer_gate.py >transfer-gate.log; then
    INTERPRETER_TARGET=heldout "$py" evaluate.py >transfer-evaluate.log 2>&1
    INTERPRETER_TARGET=heldout "$py" live.py test >transfer-live.log 2>&1
fi
"$py" summarize.py
"$py" benchmark64.py >profile64.log 2>&1
