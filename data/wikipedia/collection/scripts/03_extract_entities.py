"""Step 3 - entity extractor: mentions (hyperlinks, self-name, coreference), sentence
spans and spatial triggers for every pooled paragraph; hyperlink titles are
resolved to Wikidata QIDs through the article's own links (pageprops).

Outputs: data/processed/title_qid_map.jsonl, data/processed/paragraph_annotations.jsonl
"""
import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, PROCESSED, RAW, append_jsonl, get_logger, load_config, read_jsonl, write_jsonl
from spatialcorpus.lexicon import Lexicon
from spatialcorpus.mediawiki import make_client, resolve_titles
from spatialcorpus.mentions import extract_mentions
from spatialcorpus.paragraphs import sentence_spans

cfg = load_config()
log = get_logger("03_extract_entities")
lex = Lexicon()
articles = {a["title"]: a for a in read_jsonl(RAW / "articles.jsonl")}
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--first-n", type=int, default=None, help="only the first N pooled paragraphs per category (pilot re-runs)")
args = ap.parse_args()
pars = [p for c in CATEGORIES for p in list(read_jsonl(RAW / c / "paragraphs.jsonl"))[:args.first_n]]
log.info("paragraphs in pool: %d", len(pars))

# ---- same-article link propagation: Wikipedia links a name only at its first occurrence;
# a later unlinked occurrence of the same anchor text in the same article gets the
# article's own link target (only if that anchor text has ONE target in the article).
import re
from spatialcorpus.common import norm_ws
from spatialcorpus.mediawiki import parse_article
from spatialcorpus.paragraphs import split_paragraphs
mw = make_client(cfg)
art_links = {}
for title in sorted({p["article_title"] for p in pars}):
    a = articles.get(title)
    parsed = parse_article(mw, cfg, title=title) if a else None   # served from the cache
    m = {}
    if parsed and parsed["revid"] == a["revid"]:
        for par in split_paragraphs(parsed["html"]):
            for l in par["links"]:
                if not l["red_link"] and len(l["surface"]) >= 3 and l["surface"][0].isupper():
                    m.setdefault(l["surface"], set()).add(l["target"])
    art_links[title] = {k: next(iter(v)) for k, v in m.items() if len(v) == 1}
propagated = {}
for p in pars:
    nt = norm_ws(p["text"])
    taken = [(l["start"], l["end"]) for l in p["links"]]
    out = []
    for anchor, target in sorted(art_links.get(p["article_title"], {}).items(), key=lambda kv: -len(kv[0])):
        for mm in re.finditer(r"(?<![\w-])" + re.escape(anchor) + r"(?![\w-])", nt):
            if all(mm.end() <= s0 or mm.start() >= e0 for s0, e0 in taken):
                taken.append((mm.start(), mm.end()))
                out.append({"start": mm.start(), "end": mm.end(), "surface": p["text"][mm.start():mm.end()], "target": target})
    propagated[p["paragraph_id"]] = out

TMAP = PROCESSED / "title_qid_map.jsonl"
tmap = {r["link_title"]: r for r in read_jsonl(TMAP)}
titles = sorted(({l["target"] for p in pars for l in p["links"] if not l["red_link"]}
                 | {x["target"] for v in propagated.values() for x in v}) - set(tmap))
log.info("titles to resolve: %d (cached %d)", len(titles), len(tmap))
if titles:
    client = make_client(cfg)
    for i in range(0, len(titles), 500):
        res = resolve_titles(client, cfg, titles[i:i + 500])
        for t, r in res.items():
            tmap[t] = r
            append_jsonl(TMAP, r)
        log.info("resolved %d/%d", min(i + 500, len(titles)), len(titles))

out = []
for p in pars:
    art = articles.get(p["article_title"], {"title": p["article_title"], "qid": p.get("article_qid")})
    ms = extract_mentions(p, art)
    # add propagated links where no other mention is
    for x in propagated.get(p["paragraph_id"], []):
        if all(x["end"] <= m["start"] or x["start"] >= m["end"] for m in ms):
            ms.append({"start": x["start"], "end": x["end"], "surface": x["surface"], "kind": "link",
                       "link_title": x["target"], "propagated_from_article": True})
    ms.sort(key=lambda m: m["start"])
    for i, m in enumerate(ms):
        m["mention_id"] = f"{p['paragraph_id']}_m{i:02d}"
    for m in ms:
        if m["kind"] == "link":
            r = tmap.get(m["link_title"], {})
            m.update({"qid": r.get("qid"), "resolved_title": r.get("resolved_title"),
                      "disambiguation_page": r.get("disambiguation", False), "via_redirect": r.get("via_redirect", False),
                      "redirect_fragment": r.get("redirect_fragment"), "missing_page": r.get("missing", False)})
        elif m["kind"] in ("self_name", "coreference", "pronoun"):
            m.update({"qid": art.get("qid"), "resolved_title": art["title"]})
        else:
            m.update({"qid": None, "resolved_title": None})
    trig = [t.to_dict() for t in lex.find(p["text"])]
    out.append({"paragraph_id": p["paragraph_id"], "primary_category": p["primary_category"],
                "article_title": p["article_title"], "article_qid": art.get("qid"),
                "subject_noun": art.get("subject_noun"), "sentences": sentence_spans(p["text"]),
                "mentions": ms, "triggers": trig})
n = write_jsonl(PROCESSED / "paragraph_annotations.jsonl", out)
log.info("wrote %d paragraph annotations; mentions=%d triggers=%d", n,
         sum(len(o["mentions"]) for o in out), sum(len(o["triggers"]) for o in out))
