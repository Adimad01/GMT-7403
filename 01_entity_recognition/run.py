"""Step 1: detect spatial entities and indicators in a paragraph, and link entities to Wikidata/OSM.

Usage:
    python 01_entity_recognition/run.py --input data/wikipedia/processed/paragraphs.jsonl --run <name>

Writes 01_entity_recognition/outputs/<name>/entities.jsonl and a run.json with the settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl  # noqa: E402,F401
from common import schema  # noqa: E402,F401


def recognize_and_link(record: dict) -> dict:
    """See README.md for the input and output contracts."""
    raise NotImplementedError("Step not implemented yet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder")
    args = ap.parse_args()
    out = Path(__file__).parent / "outputs" / args.run / "entities.jsonl"
    n = write_jsonl(out, (recognize_and_link(r) for r in read_jsonl(args.input)))
    print(f"{n} records -> {out}")


if __name__ == "__main__":
    main()
