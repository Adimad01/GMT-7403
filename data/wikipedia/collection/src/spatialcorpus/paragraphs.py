"""Split parsed Wikipedia HTML into paragraphs with section headings, text and link offsets.

Only top-level <p> elements of the article body are kept (infoboxes, tables,
lists, figures, navboxes are not paragraphs). Reference markers ([1]),
edit links and the coordinates widget are removed from the text; the raw
HTML of the paragraph is kept unchanged for provenance.
"""
from __future__ import annotations

import re
from urllib.parse import unquote, urlparse, parse_qs

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

SKIP_CLASSES = {"reference", "mw-ref", "mw-editsection", "noprint", "Z3988", "mw-cite-backlink",
                "geo-nondefault", "geo-multi-punct", "sortkey", "mwe-math-mathml-inline", "error"}
SKIP_IDS = {"coordinates"}
BAD_NS = ("File:", "Image:", "Help:", "Category:", "Special:", "Wikipedia:", "Template:", "Portal:",
          "Talk:", "Template talk:", "Module:", "Draft:", "User:", "MOS:", "WP:")


def _skip(tag: Tag) -> bool:
    if tag.name in ("style", "script", "link", "meta"):
        return True
    cls = set(tag.get("class") or [])
    if cls & SKIP_CLASSES:
        return True
    if tag.get("id") in SKIP_IDS:
        return True
    if tag.name == "sup" and ("reference" in cls or (tag.get("id") or "").startswith("cite_ref")):
        return True
    if tag.name == "span" and tag.get("style", "").replace(" ", "").startswith("display:none"):
        return True
    return False


def _link_target(href: str):
    """Return (title, is_red_link) for an internal article link, else None."""
    if not href:
        return None
    if href.startswith("/wiki/") or href.startswith("./"):
        t = href.split("/wiki/", 1)[1] if href.startswith("/wiki/") else href[2:]
        t = unquote(t.split("#", 1)[0]).replace("_", " ")
        if not t or t.startswith(BAD_NS):
            return None
        return t, False
    if href.startswith("/w/index.php"):
        q = parse_qs(urlparse(href).query)
        if q.get("redlink") == ["1"] and q.get("title"):
            t = q["title"][0].replace("_", " ")
            if t.startswith(BAD_NS):
                return None
            return t, True
    return None


def paragraph_text(p: Tag):
    """Flatten a <p> into text; return (text, links) with character offsets into text."""
    parts: list[str] = []
    links: list[dict] = []
    pos = 0

    def walk(node):
        nonlocal pos
        for ch in node.children:
            if isinstance(ch, Comment):
                continue
            if isinstance(ch, NavigableString):
                s = str(ch)
                parts.append(s)
                pos += len(s)
                continue
            if not isinstance(ch, Tag) or _skip(ch):
                continue
            if ch.name == "br":
                parts.append(" ")
                pos += 1
                continue
            if ch.name == "a":
                tgt = _link_target(ch.get("href", ""))
                start = pos
                walk(ch)
                if tgt and pos > start:
                    links.append({"start": start, "end": pos, "target": tgt[0], "red_link": tgt[1],
                                  "fragment": unquote(ch.get("href", "").split("#", 1)[1]) if "#" in ch.get("href", "") else None})
                continue
            walk(ch)

    walk(p)
    text = "".join(parts)
    # strip leading/trailing whitespace and shift offsets
    lstrip = len(text) - len(text.lstrip())
    text = text.strip()
    out_links = []
    for l in links:
        s, e = l["start"] - lstrip, l["end"] - lstrip
        s = max(0, s)
        e = min(len(text), e)
        surf = text[s:e]
        # trim whitespace inside anchor
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out_links.append({**l, "start": s, "end": e, "surface": text[s:e]})
    return text, out_links


def iter_blocks(root: Tag):
    for ch in root.children:
        if not isinstance(ch, Tag):
            continue
        cls = set(ch.get("class") or [])
        if ch.name == "section":
            yield from iter_blocks(ch)
        elif ch.name == "div" and "mw-heading" in cls:
            h = ch.find(re.compile(r"^h[2-6]$"))
            if h:
                yield ("heading", int(h.name[1]), h.get_text(" ", strip=True))
        elif re.fullmatch(r"h[2-6]", ch.name or ""):
            yield ("heading", int(ch.name[1]), ch.get_text(" ", strip=True))
        elif ch.name == "p":
            yield ("p", ch)


def split_paragraphs(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("div", class_="mw-parser-output") or soup
    stack: list[tuple[int, str]] = []
    out = []
    idx = 0
    for blk in iter_blocks(root):
        if blk[0] == "heading":
            _, lvl, name = blk
            stack = [s for s in stack if s[0] < lvl] + [(lvl, name)]
            continue
        p = blk[1]
        if "mw-empty-elt" in (p.get("class") or []):
            continue
        text, links = paragraph_text(p)
        if not text:
            continue
        out.append({
            "paragraph_index": idx,
            "section": stack[-1][1] if stack else "(lead)",
            "section_path": " > ".join(s[1] for s in stack) if stack else "(lead)",
            "text": text, "html": str(p), "links": links,
        })
        idx += 1
    return out


_ABBR = r"(?<!\bSt)(?<!\bMt)(?<!\bFt)(?<!\bNo)(?<!\bvs)(?<!\bc)(?<!\bca)(?<!\bapprox)(?<!\bU\.S)(?<!\bJr)(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bSte)(?<!\b[A-Z])"
_SENT = re.compile(_ABBR + r"[.!?](?:[\"”’)]*)\s+(?=[A-Z0-9\"“(])")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for m in _SENT.finditer(text):
        end = m.start() + 1
        spans.append((start, end))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans
