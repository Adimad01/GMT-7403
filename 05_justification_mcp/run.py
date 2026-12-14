"""Step 5: justify each answer with its graph path and tool calls, and test faithfulness.

Usage:
    python 05_justification_mcp/run.py --input 04_graph_reasoning/outputs/RUN/answers.jsonl --run <name>

Writes 05_justification_mcp/outputs/<name>/justified.jsonl and a run.json with the settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl  # noqa: E402,F401
from common import schema  # noqa: E402,F401


def justify(record: dict) -> dict:
    """See README.md for the input and output contracts."""
    raise NotImplementedError("Step not implemented yet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder")
    args = ap.parse_args()
    out = Path(__file__).parent / "outputs" / args.run / "justified.jsonl"
    n = write_jsonl(out, (justify(r) for r in read_jsonl(args.input)))
    print(f"{n} records -> {out}")


if __name__ == "__main__":
    main()
