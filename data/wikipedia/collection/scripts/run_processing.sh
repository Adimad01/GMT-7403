#!/bin/sh
# Steps 3-8 (extraction, enrichment, resolution, validation, reports). Resumable.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
set -e
$PY scripts/03_extract_entities.py
$PY scripts/04_enrich_wikidata.py
$PY scripts/05_enrich_osm.py
$PY scripts/06_resolve_entities.py
$PY scripts/07_validate.py
$PY scripts/08_report.py
