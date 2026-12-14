"""Step 3: merge triplets into a two-layer spatial graph (expressed / computed / inferred edges).

Usage:
    python 03_text_to_graph/run.py --input 02_text_to_triplets/outputs/RUN/triplets.jsonl --run <name>

Writes 03_text_to_graph/outputs/<name>/graph.jsonl (one SpatialGraph per line) and a run.json with the settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl  # noqa: E402,F401
from common import schema  # noqa: E402,F401


def build_graph(record: dict) -> dict:
    """See README.md for the input and output contracts."""
    raise NotImplementedError("Step not implemented yet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder")
    args = ap.parse_args()
    out = Path(__file__).parent / "outputs" / args.run / "graph.jsonl"
    n = write_jsonl(out, (build_graph(r) for r in read_jsonl(args.input)))
    print(f"{n} records -> {out}")


if __name__ == "__main__":
    main()
