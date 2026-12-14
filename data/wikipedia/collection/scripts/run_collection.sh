#!/bin/sh
# Steps 1-2 (network-bound collection). Resumable: re-run to continue.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
$PY scripts/01_explore.py "$@" && $PY scripts/02_extract_paragraphs.py
