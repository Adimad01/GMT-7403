"""Paths, configuration, logging and JSONL/CSV helpers shared by every step."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
FINAL = DATA / "final"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
CACHE = RAW / "_cache"

CATEGORIES = [
    "topological", "metric", "cardinal", "relative_directional",
    "approximate", "directional_motion", "relative",
]


def load_config() -> dict:
    with open(CONFIG / "collection_config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_lexicon() -> dict:
    with open(CONFIG / "spatial_lexicon.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def log_event(kind: str, **fields) -> None:
    """Append a structured event (API failure, linking ambiguity...) to logs/<kind>.jsonl."""
    LOGS.mkdir(parents=True, exist_ok=True)
    fields = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
    with open(LOGS / f"{kind}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(fields, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    if not Path(path).exists():
        return iter(())
    def gen():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    return gen()


def append_jsonl(path: Path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, recs: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items()})


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


# Length-preserving whitespace normalisation (offsets are unchanged).
_WS = {0x00A0: " ", 0x2009: " ", 0x202F: " ", 0x2007: " ", 0x200A: " ", 0x2002: " ", 0x2003: " ", 0x2011: "-", 0x2010: "-"}


def norm_ws(text: str) -> str:
    return text.translate(_WS)
