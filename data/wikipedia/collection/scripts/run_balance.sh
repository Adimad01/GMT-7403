#!/bin/sh
# Predicate balancing round: process re-scanned paragraphs, search, fetch, reprocess, report.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
set -e
scripts/run_processing.sh
$PY scripts/10_balance_predicates.py status
$PY scripts/10_balance_predicates.py explore --offset "${OFFSET:-0}"
$PY scripts/10_balance_predicates.py collect --max-fetches "${FETCHES:-3000}"
scripts/run_processing.sh
$PY scripts/10_balance_predicates.py status
