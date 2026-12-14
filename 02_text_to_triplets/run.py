"""Step 2: turn each entity pair and spatial indicator into a canonical triplet.

Usage:
    python 02_text_to_triplets/run.py --input 01_entity_recognition/outputs/RUN/entities.jsonl --run <name>

Writes 02_text_to_triplets/outputs/<name>/triplets.jsonl and a run.json with the settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl  # noqa: E402,F401
from common import schema  # noqa: E402,F401


def extract_triplets(record: dict) -> dict:
    """See README.md for the input and output contracts."""
    raise NotImplementedError("Step not implemented yet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder")
    args = ap.parse_args()
    out = Path(__file__).parent / "outputs" / args.run / "triplets.jsonl"
    n = write_jsonl(out, (extract_triplets(r) for r in read_jsonl(args.input)))
    print(f"{n} records -> {out}")


if __name__ == "__main__":
    main()
