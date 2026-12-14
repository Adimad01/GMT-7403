"""Step 2 - paragraph extractor.

For each category, walks the candidate articles (topics interleaved), fetches
the parsed article through the MediaWiki API (revision pinned), splits it
into paragraphs and keeps complete paragraphs in which the category lexicon
fires. Paragraph text is never edited (only reference markers are dropped
from `text`; the original paragraph HTML is kept in `html`).

Outputs: data/raw/<category>/paragraphs.jsonl, data/raw/articles.jsonl.
--from-manifest <csv> re-fetches the exact revisions/paragraphs listed in a
source manifest (reproduction of a published version).
"""
import argparse
import csv
import re
import time
from collections import defaultdict

import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, RAW, append_jsonl, get_logger, load_config, norm_ws, read_jsonl, sha1
from spatialcorpus.lexicon import Lexicon
from spatialcorpus.mediawiki import article_url, make_client, parse_article, revision_url
from spatialcorpus.mentions import subject_nouns_from_lead
from spatialcorpus.paragraphs import split_paragraphs

ap = argparse.ArgumentParser()
ap.add_argument("--categories", nargs="*", default=CATEGORIES)
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--target", type=int, default=None, help="override pool target per category")
ap.add_argument("--from-manifest", default=None)
args = ap.parse_args()

cfg = load_config()
log = get_logger("02_extract_paragraphs")
client = make_client(cfg)
lex = Lexicon()
ccfg = cfg["collection"]
target = args.target or (ccfg["pilot_pool_per_category"] if args.pilot else ccfg["pool_target_per_category"])
topic_nouns = {t: v["nouns"] for t, v in cfg["topics"].items()}
ARTICLES = RAW / "articles.jsonl"
articles = {a["title"]: a for a in read_jsonl(ARTICLES)}

pool_ids, pool_hashes, pool_count = set(), set(), defaultdict(int)
for c in CATEGORIES:
    for p in read_jsonl(RAW / c / "paragraphs.jsonl"):
        pool_ids.add(p["paragraph_id"])
        pool_hashes.add(p["text_sha1"])
        pool_count[c] += 1


def get_article(title=None, oldid=None, topic=None):
    a = parse_article(client, cfg, title=title, oldid=oldid)
    if not a:
        return None, None
    pars = split_paragraphs(a["html"])
    lead = pars[0]["text"] if pars else ""
    nouns, head = subject_nouns_from_lead(lead, topic_nouns)
    meta = {"title": a["title"], "pageid": a["pageid"], "revid": a["revid"], "qid": a["wikibase_item"],
            "url": article_url(a["title"]), "revision_url": revision_url(a["revid"]),
            "disambiguation": a["disambiguation"], "subject_noun": head, "subject_nouns": nouns,
            "topic": topic, "n_paragraphs": len(pars), "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a["title"] not in articles:
        articles[a["title"]] = meta
        append_jsonl(ARTICLES, meta)
    return articles[a["title"]], pars


HAS_ANCHOR = re.compile(r"\s*(?:\([^()]*\)\s*)?(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,3}[A-Z]")


def plausible(par, trig, cat):
    """Cheap pre-filter (before Wikidata): a link or a capitalised name follows the trigger,
    or (metric attributes) the trigger has a number and a link/capitalised word precedes it."""
    after = norm_ws(par["text"][trig.end:trig.end + 80])
    link_after = any(trig.end <= l["start"] <= trig.end + 60 for l in par["links"])
    if trig.args == "quantity":
        return trig.groups.get("num") is not None
    if trig.args == "dir_reverse":
        return any(abs(l["end"] - trig.start) <= 3 for l in par["links"]) or link_after
    return link_after or bool(HAS_ANCHOR.match(after))


def make_record(meta, par, cat, cand):
    pid = f"enwiki-{meta['pageid']}-r{meta['revid']}-p{par['paragraph_index']:03d}"
    return {
        "paragraph_id": pid, "primary_category": cat, "topic": cand.get("topic"),
        "article_title": meta["title"], "pageid": meta["pageid"], "revid": meta["revid"],
        "article_qid": meta["qid"], "url": meta["url"], "revision_url": meta["revision_url"],
        "section": par["section"], "section_path": par["section_path"], "paragraph_index": par["paragraph_index"],
        "text": par["text"], "html": par["html"], "links": par["links"], "text_sha1": sha1(par["text"]),
        "n_chars": len(par["text"]), "collection_query": cand.get("query"),
        "retrieved_at": meta["retrieved_at"], "license": "CC BY-SA 4.0 (Wikipedia contributors)",
    }


if args.from_manifest:
    with open(args.from_manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        meta, pars = get_article(oldid=int(r["revid"]), topic=r.get("topic"))
        par = next((p for p in pars or [] if p["paragraph_index"] == int(r["paragraph_index"])), None)
        if not par:
            log.warning("manifest row not found: %s", r)
            continue
        rec = make_record(meta, par, r["primary_category"], {"topic": r.get("topic"), "query": r.get("collection_query")})
        if rec["paragraph_id"] in pool_ids:
            continue
        if rec["text_sha1"] != r.get("text_sha1", rec["text_sha1"]):
            log.warning("text hash differs for %s (parser output changed)", rec["paragraph_id"])
        append_jsonl(RAW / r["primary_category"] / "paragraphs.jsonl", rec)
        pool_ids.add(rec["paragraph_id"])
    raise SystemExit(0)

for cat in args.categories:
    if pool_count[cat] >= target:
        log.info("%s: pool already has %d >= %d", cat, pool_count[cat], target)
        continue
    done = {r["title"] for r in read_jsonl(RAW / cat / "processed_titles.jsonl")}
    cands = [c for c in read_jsonl(RAW / cat / "candidates.jsonl") if c["title"] not in done]
    by_topic = defaultdict(list)
    for c in cands:
        by_topic[c["topic"]].append(c)
    for v in by_topic.values():
        v.sort(key=lambda c: c["rank"])
    order = []
    while any(by_topic.values()):
        for t in list(by_topic):
            if by_topic[t]:
                order.append(by_topic[t].pop(0))
    for cand in order:
        if pool_count[cat] >= target:
            break
        try:
            meta, pars = get_article(title=cand["title"], topic=cand["topic"])
        except Exception as ex:
            log.warning("parse failed %s: %s", cand["title"], ex)
            continue
        kept = 0
        reason = "ok"
        if not meta:
            reason = "missing"
        elif meta["disambiguation"]:
            reason = "disambiguation_page"
        else:
            scored = []
            for par in pars:
                n = len(par["text"])
                if n < ccfg["min_paragraph_chars"] or n > ccfg["max_paragraph_chars"]:
                    continue
                h = sha1(par["text"])
                pid = f"enwiki-{meta['pageid']}-r{meta['revid']}-p{par['paragraph_index']:03d}"
                if pid in pool_ids or h in pool_hashes:
                    continue
                trigs = [t for t in lex.find(par["text"], [cat]) if plausible(par, t, cat)]
                if not trigs:
                    continue
                scored.append((len(trigs), len(par["links"]), -par["paragraph_index"], par))
            scored.sort(key=lambda s: s[:3], reverse=True)
            for s in scored[:ccfg["max_paragraphs_per_article_per_category"]]:
                rec = make_record(meta, s[3], cat, cand)
                append_jsonl(RAW / cat / "paragraphs.jsonl", rec)
                pool_ids.add(rec["paragraph_id"])
                pool_hashes.add(rec["text_sha1"])
                pool_count[cat] += 1
                kept += 1
            if not scored:
                reason = "no_matching_paragraph"
        append_jsonl(RAW / cat / "processed_titles.jsonl", {"title": cand["title"], "kept": kept, "reason": reason})
    log.info("%s: pool size %d (target %d)", cat, pool_count[cat], target)
log.info("requests=%d cache_hits=%d", client.n_requests, client.n_cache_hits)
