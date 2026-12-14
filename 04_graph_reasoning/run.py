"""Step 4: answer multi-hop spatial questions (B1 text, B2 text+tools, B3 graph, P graph+MCP).

Usage:
    python 04_graph_reasoning/run.py --input 04_graph_reasoning/questions.jsonl --run <name>

Writes 04_graph_reasoning/outputs/<name>/answers.jsonl and a run.json with the settings.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.io import read_jsonl, write_jsonl  # noqa: E402,F401
from common import schema  # noqa: E402,F401


def answer_question(record: dict) -> dict:
    """See README.md for the input and output contracts."""
    raise NotImplementedError("Step not implemented yet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder")
    args = ap.parse_args()
    out = Path(__file__).parent / "outputs" / args.run / "answers.jsonl"
    n = write_jsonl(out, (answer_question(r) for r in read_jsonl(args.input)))
    print(f"{n} records -> {out}")


if __name__ == "__main__":
    main()
