"""Compile the trigger lexicon and find non-overlapping spatial triggers in a text."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .common import load_lexicon, norm_ws


@dataclass
class Pattern:
    category: str
    id: str
    predicate: str
    args: str
    regex: re.Pattern
    source: str
    exclude_context: re.Pattern | None = None


@dataclass
class Trigger:
    category: str
    pattern_id: str
    predicate: str
    args: str
    start: int
    end: int
    text: str
    groups: dict = field(default_factory=dict)
    composite_of: str | None = None   # id of the metric trigger this cardinal one is nested in

    def to_dict(self):
        return {k: getattr(self, k) for k in ("category", "pattern_id", "predicate", "args", "start", "end", "text", "groups", "composite_of")}


def _norm_dir(d: str | None) -> str | None:
    if not d:
        return None
    return d.lower().replace("-", "").replace(" ", "")


class Lexicon:
    def __init__(self, lex: dict | None = None):
        lex = lex or load_lexicon()
        self.order = lex["category_order"]
        self.macros = lex["macros"]
        self.patterns: list[Pattern] = []
        self.descriptions = {c: v["description"] for c, v in lex["categories"].items()}
        for cat, spec in lex["categories"].items():
            for p in spec["patterns"]:
                src = p["regex"]
                for _ in range(3):
                    for k, v in self.macros.items():
                        src = src.replace(f"@{k}@", v)
                flags = 0 if p.get("case_sensitive") else re.IGNORECASE
                exc = re.compile(p["exclude_context"], re.IGNORECASE) if p.get("exclude_context") else None
                self.patterns.append(Pattern(cat, p["id"], p["predicate"], p["args"], re.compile(src, flags), p["regex"], exc))

    def find(self, text: str, categories: list[str] | None = None) -> list[Trigger]:
        t = norm_ws(text)
        cands: list[Trigger] = []
        for p in self.patterns:
            for m in p.regex.finditer(t):
                if m.end() <= m.start():
                    continue
                if p.exclude_context is not None and p.exclude_context.search(t[max(0, m.start() - 80):m.start()]):
                    continue
                g = {k: v for k, v in m.groupdict().items() if v is not None}
                pred = p.predicate
                if "{dir}" in pred:
                    pred = pred.replace("{dir}", _norm_dir(g.get("dir")) or "?")
                if "{side}" in pred:
                    pred = pred.replace("{side}", (g.get("side") or "?").lower())
                if "dir" in g:
                    g["dir"] = _norm_dir(g["dir"])
                cands.append(Trigger(p.category, p.id, pred, p.args, m.start(), m.end(), text[m.start():m.end()], g))
        # longest first, then category order
        rank = {c: i for i, c in enumerate(self.order)}
        cands.sort(key=lambda c: (-(c.end - c.start), rank[c.category], c.start))
        kept: list[Trigger] = []
        for c in cands:
            conflict = False
            for k in kept:
                if c.start < k.end and k.start < c.end:
                    # allowed composite: cardinal nested inside a metric distance trigger
                    if (k.category == "metric" and k.predicate == "distance" and c.category == "cardinal"
                            and k.start <= c.start and c.end <= k.end and c.pattern_id == "car_dir_of"):
                        c.composite_of = f"{k.pattern_id}@{k.start}"
                        continue
                    conflict = True
                    break
            if not conflict:
                kept.append(c)
        kept.sort(key=lambda c: c.start)
        # a metric value inside the unit-conversion parenthesis of the previous
        # metric value ("231-hectare (570-acre)") is the same measure: drop it
        drop = set()
        for i, c in enumerate(kept):
            if c.category != "metric":
                continue
            for k in kept[:i]:
                if k.category == "metric" and k.end <= c.start and re.fullmatch(r"\s*\(\s*", t[k.end:c.start]):
                    drop.add(id(c))
        kept = [k for k in kept if id(k) not in drop]
        if categories:
            kept = [k for k in kept if k.category in categories]
        return kept
