"""Entity mentions of a paragraph: hyperlinks, article self-name, coreferences.

Mention kinds
  link         hyperlink to an existing article (QID from pageprops, later)
  red_link     hyperlink to a non-existing article (no QID -> unresolved)
  self_name    the article title written in the text (QID of the article)
  coreference  definite NP "the town", "the lake" whose head noun is the
               article subject noun found in the lead (QID of the article)
  pronoun      sentence-initial "It" (QID of the article, low confidence)
  unlinked     capitalised name in an argument slot without a hyperlink
               (created in relations.py; status unresolved)
"""
from __future__ import annotations

import re

from .common import norm_ws

STOP_TITLE = re.compile(r"\s*\(.*\)$")


def title_base(title: str) -> str:
    t = STOP_TITLE.sub("", title)
    if "," in t:
        t = t.split(",", 1)[0]
    return t.strip()


def subject_nouns_from_lead(lead_text: str, topic_nouns: dict[str, list[str]]) -> tuple[list[str], str | None]:
    """Find the head noun of the definitional lead sentence ("X is a comune in ...")."""
    all_nouns = {n: grp for grp, ns in topic_nouns.items() for n in ns}
    m = re.search(r"\b(?:is|was|are|were)\s+(?:a|an|the|one\s+of\s+the)\s+(.{0,140})", norm_ws(lead_text or ""))
    if m:
        for w in re.findall(r"[A-Za-z-]+", m.group(1)):
            wl = w.lower()
            base = wl[:-1] if wl.endswith("s") and wl[:-1] in all_nouns else wl
            if base in all_nouns:
                grp = all_nouns[base]
                return sorted(set(topic_nouns[grp]) | {base}), base
    return [], None


def extract_mentions(par: dict, article: dict) -> list[dict]:
    text = par["text"]
    nt = norm_ws(text)
    pid = par["paragraph_id"]
    ms: list[dict] = []
    for l in par["links"]:
        ms.append({"start": l["start"], "end": l["end"], "surface": text[l["start"]:l["end"]],
                   "kind": "red_link" if l["red_link"] else "link", "link_title": l["target"],
                   "link_fragment": l.get("fragment")})

    def free(s, e):
        return all(e <= m["start"] or s >= m["end"] for m in ms)

    # article self-name
    base = title_base(article["title"])
    if len(base) >= 3:
        for m in re.finditer(r"(?<![\w-])" + re.escape(base) + r"(?![\w-])", nt):
            w = nt[max(0, m.start() - 25):m.start()]
            if re.search(r"[A-Z][\w'’-]*\s$", w) and not re.search(r"\b(?:The|This|That|A|An|In|At|On|From|Near|By|Its|To|Of|And|Or|With|For|As)\s$", w):
                continue   # part of a longer name ("Lower Red Lake" for the article "Red Lake")
            if free(m.start(), m.end()):
                ms.append({"start": m.start(), "end": m.end(), "surface": text[m.start():m.end()],
                           "kind": "self_name", "link_title": article["title"]})
    # definite-NP coreference to the article subject
    nouns = article.get("subject_nouns") or []
    if nouns:
        alt = "|".join(sorted((re.escape(n) for n in nouns), key=len, reverse=True))
        rx = re.compile(r"\b(?:[Tt]he|[Tt]his)\s+(?:(?:(?!(?:of|the|a|an|and|in|on|at|or|to)\b)[a-z0-9][\w.-]*|\([^()]{0,24}\))\s+){0,3}?(?:" + alt + r")\b(?!\s+of\b)(?!['’]s\b)(?!\s+[A-Z])(?![-'])")
        for m in rx.finditer(nt):
            if free(m.start(), m.end()):
                ms.append({"start": m.start(), "end": m.end(), "surface": text[m.start():m.end()],
                           "kind": "coreference", "link_title": article["title"]})
    # pronoun "It" (sentence-initial), "it" after a comma or after a sentence adverb
    VERBS = (r"(?:is|was|passes|runs|flows|lies|crosses|continues|enters|turns|follows|heads|reaches|rises|forms|then|"
             r"also|joins|meets|curves|bends|travels|winds|mainly|mostly|largely|primarily|generally|encompasses|covers|has|contains)\b")
    prx = re.compile(r"(?:^|(?<=[.;!?]\s))(?P<p>It)(?=\s+[a-z])"
                     r"|(?<=,\s)(?P<q>it)(?=\s+" + VERBS + r")"
                     r"|\b(?:Further|Then|Later|Here|There|Thereafter|Downstream|Upstream|Finally|Eventually|Subsequently|Next|Today|Now),?\s(?P<r>it)(?=\s+" + VERBS + r")")
    for m in prx.finditer(nt):
        g = next(k for k in ("p", "q", "r") if m.group(k))
        s0, e0 = m.start(g), m.end(g)
        if free(s0, e0):
            ms.append({"start": s0, "end": e0, "surface": text[s0:e0], "kind": "pronoun",
                       "link_title": article["title"]})
    ms.sort(key=lambda m: m["start"])
    for i, m in enumerate(ms):
        m["mention_id"] = f"{pid}_m{i:02d}"
    return ms


def alias_self_mentions(par: dict, mentions: list[dict], names: list[str], qid: str, title: str) -> list[dict]:
    """Extra self-name mentions from the Wikidata label/aliases of the article item (e.g. "US 71")."""
    text = par["text"]
    nt = norm_ws(text)
    out = []
    taken = [(m["start"], m["end"]) for m in mentions]
    for n in sorted({n for n in names if n and len(n) >= 3}, key=len, reverse=True):
        for m in re.finditer(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", nt):
            if all(m.end() <= s or m.start() >= e for s, e in taken):
                taken.append((m.start(), m.end()))
                out.append({"start": m.start(), "end": m.end(), "surface": text[m.start():m.end()], "kind": "self_name",
                            "link_title": title, "qid": qid, "resolved_title": title, "alias_match": n,
                            "mention_id": f"{par['paragraph_id']}_a{len(out):02d}"})
    return out
