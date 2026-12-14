"""Step 10 - predicate balancing.

Goal: every predicate reaches the count of the most frequent predicate of its
category (targets frozen in config/predicate_targets.yaml).

  targets   freeze targets from data/final/relations.jsonl (once; --recompute to redo)
  explore   per deficit predicate, search its phrases (config predicate_search_phrases)
            restricted to all topic infobox templates -> data/raw/_balance/candidates.jsonl
  collect   1) re-scan the articles already in the cache (no API call), then
            2) fetch candidate articles; from every article, keep the paragraphs in which the
            trigger of a predicate still in deficit fires (several predicates per article).
            Paragraph quotas = deficit / estimated yield (accepted relations per trigger,
            measured on data/processed/relations_validated.jsonl).
            Paragraphs go to data/raw/<category>/paragraphs.jsonl with `target_predicates`.
  status    current counts vs targets -> reports/predicate_balance.{csv,md}

Then run scripts/run_processing.sh (steps 03-08). Re-running `targets` is not
needed; `collect` recomputes deficits from the latest data/final.
"""
import argparse
import math
import re
import time
from collections import Counter, defaultdict

import yaml

import _bootstrap  # noqa: F401
from spatialcorpus.common import (CATEGORIES, CONFIG, FINAL, PROCESSED, RAW, REPORTS, append_jsonl, get_logger,
                                  load_config, norm_ws, read_jsonl, sha1, write_csv)
from spatialcorpus.lexicon import Lexicon
from spatialcorpus.mediawiki import article_url, make_client, parse_article, revision_url, search
from spatialcorpus.mentions import subject_nouns_from_lead
from spatialcorpus.paragraphs import split_paragraphs

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["targets", "explore", "collect", "status"])
ap.add_argument("--recompute", action="store_true")
ap.add_argument("--offset", type=int, default=0, help="search offset (second round: 100)")
ap.add_argument("--cache-only", action="store_true", help="collect: only re-scan cached articles")
ap.add_argument("--max-fetches", type=int, default=None)
ap.add_argument("--quota-factor", type=float, default=1.0, help="multiply paragraph quotas")
args = ap.parse_args()

cfg = load_config()
bcfg = cfg["balance"]
log = get_logger("10_balance_predicates")
TFILE = CONFIG / "predicate_targets.yaml"
BAL = RAW / "_balance"
lex = Lexicon()
DIRS = ["north", "south", "east", "west", "northeast", "northwest", "southeast", "southwest"]


def lexicon_predicates():
    exp = defaultdict(set)
    for p in lex.patterns:
        ps = [p.predicate]
        if "{dir}" in p.predicate:
            ps = [p.predicate.replace("{dir}", d) for d in DIRS]
        if "{side}" in p.predicate:
            ps = [p.predicate.replace("{side}", s) for s in ("left", "right")]
        exp[p.category] |= set(ps)
    return exp


def current_counts():
    c = defaultdict(Counter)
    for r in read_jsonl(FINAL / "relations.jsonl"):
        c[r["category"]][r["predicate"]] += 1
    return c


def load_targets():
    return yaml.safe_load(open(TFILE, encoding="utf-8"))["targets"]


def deficits():
    t = load_targets()
    c = current_counts()
    return {(cat, p): max(0, v["target"] - c[cat][p]) for cat, ps in t.items() for p, v in ps.items()}, c, t


def status():
    t = load_targets()
    c = current_counts()
    rows = []
    for cat in CATEGORIES:
        for p, v in sorted(t[cat].items(), key=lambda kv: -kv[1]["frozen_count"]):
            n = c[cat][p]
            rows.append({"category": cat, "predicate": p, "frozen_count": v["frozen_count"], "target": v["target"],
                         "current": n, "remaining": max(0, v["target"] - n), "reached": n >= v["target"],
                         "pct_of_target": round(100 * n / v["target"], 1) if v["target"] else None})
    write_csv(REPORTS / "predicate_balance.csv", rows)
    L = ["# Predicate balance", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/10_balance_predicates.py status`.",
         "Target of a predicate = count of the most frequent predicate of its category in the frozen version "
         f"({yaml.safe_load(open(TFILE))['frozen_from']}).", "",
         "| category | predicate | frozen | target | now | remaining | % of target |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['category']} | {r['predicate']} | {r['frozen_count']} | {r['target']} | {r['current']} | {r['remaining']} | {r['pct_of_target']}% |")
    tot_t = sum(r["target"] for r in rows)
    tot_n = sum(min(r["current"], r["target"]) for r in rows)
    L += ["", f"Coverage of targets (capped at target): {tot_n}/{tot_t} ({100 * tot_n / tot_t:.1f}%). "
          f"Predicates at target: {sum(r['reached'] for r in rows)}/{len(rows)}."]
    (REPORTS / "predicate_balance.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-1:]))


# ------------------------------------------------------------------ targets
if args.mode == "targets":
    if TFILE.exists() and not args.recompute:
        raise SystemExit(f"{TFILE} exists (frozen); use --recompute to overwrite")
    c = current_counts()
    exp = lexicon_predicates()
    out = {}
    for cat in CATEGORIES:
        preds = sorted(exp[cat] | set(c[cat]))
        mx = max(c[cat].values())
        out[cat] = {p: {"frozen_count": c[cat][p], "target": mx} for p in preds}
    yaml.safe_dump({"frozen_from": f"data/final/relations.jsonl as of {time.strftime('%Y-%m-%d %H:%M')}",
                    "rule": "target = max predicate count within the category", "targets": out},
                   open(TFILE, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
    log.info("targets frozen in %s", TFILE)
    status()
    raise SystemExit(0)

if args.mode == "status":
    status()
    raise SystemExit(0)

defi, counts, targets = deficits()
need = {k: v for k, v in defi.items() if v > 0}
log.info("predicates in deficit: %d, total missing relations: %d", len(need), sum(need.values()))
client = make_client(cfg)
templates = [t for spec in cfg["topics"].values() for t in spec["templates"]]

# ------------------------------------------------------------------ explore
if args.mode == "explore":
    done = {(r["query"], r["offset"]) for r in read_jsonl(BAL / "queries_done.jsonl")}
    seen = {r["title"] for r in read_jsonl(BAL / "candidates.jsonl")}
    tpl = "|".join(templates)
    for (cat, pred), d in sorted(need.items(), key=lambda kv: -kv[1]):
        for phrase in cfg["predicate_search_phrases"].get(pred, []):
            q = f'{phrase} hastemplate:"{tpl}"'
            if (q, args.offset) in done:
                continue
            try:
                hits = search(client, cfg, q, bcfg["search_limit"], args.offset)
            except Exception as ex:
                log.warning("search failed %s: %s", q, ex)
                continue
            n = 0
            for rank, h in enumerate(hits):
                if h["title"] in seen:
                    continue
                seen.add(h["title"])
                append_jsonl(BAL / "candidates.jsonl", {"category": cat, "predicate": pred, "phrase": phrase, "query": q,
                                                        "offset": args.offset, "rank": rank + args.offset,
                                                        "title": h["title"], "pageid": h["pageid"]})
                n += 1
            append_jsonl(BAL / "queries_done.jsonl", {"query": q, "offset": args.offset, "hits": len(hits), "new": n})
            log.info("%s / %s: %d hits, %d new", pred, phrase, len(hits), n)
    raise SystemExit(0)

# ------------------------------------------------------------------ collect
# yield = accepted relations per candidate relation of the predicate (pool-level measure)
vr = list(read_jsonl(PROCESSED / "relations_validated.jsonl"))
tot = Counter((r["category"], r["predicate"]) for r in vr)
acc = Counter((r["category"], r["predicate"]) for r in vr if r["status"] == "accepted")
def yld(k):
    if tot[k] >= 20:
        return max(0.05, acc[k] / tot[k])
    return bcfg["default_yield"]
quota = {k: math.ceil(args.quota_factor * d / yld(k)) for k, d in need.items()}
# subtract balance paragraphs already collected but not yet processed (resume)
processed_ids = {r["paragraph_id"] for r in read_jsonl(PROCESSED / "paragraph_annotations.jsonl")}
pool_ids, pool_hashes = set(), set()
for c in CATEGORIES:
    for p in read_jsonl(RAW / c / "paragraphs.jsonl"):
        pool_ids.add(p["paragraph_id"])
        pool_hashes.add(p["text_sha1"])
        if p.get("collection_mode") == "predicate_balance" and p["paragraph_id"] not in processed_ids:
            for tp in p.get("target_predicates", []):
                k = (tp["category"], tp["predicate"])
                if k in quota:
                    quota[k] -= 1
log.info("paragraph quotas: %s", {f"{k[1]}": v for k, v in sorted(quota.items(), key=lambda kv: -kv[1])})

articles = {a["title"]: a for a in read_jsonl(RAW / "articles.jsonl")}
topic_nouns = {t: v["nouns"] for t, v in cfg["topics"].items()}
HAS_ANCHOR = re.compile(r"\s*(?:\([^()]*\)\s*)?(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,3}[A-Z]")


def plausible(par, trig):
    after = norm_ws(par["text"][trig.end:trig.end + 80])
    link_after = any(trig.end <= l["start"] <= trig.end + 60 for l in par["links"])
    if trig.args == "quantity":
        return trig.groups.get("num") is not None
    if trig.args == "dir_reverse":
        return any(abs(l["end"] - trig.start) <= 3 for l in par["links"]) or link_after
    return link_after or bool(HAS_ANCHOR.match(after))


def get_article(title):
    a = parse_article(client, cfg, title=title)
    if not a:
        return None, None
    pars = split_paragraphs(a["html"])
    lead = pars[0]["text"] if pars else ""
    nouns, head = subject_nouns_from_lead(lead, topic_nouns)
    if a["title"] not in articles:
        meta = {"title": a["title"], "pageid": a["pageid"], "revid": a["revid"], "qid": a["wikibase_item"],
                "url": article_url(a["title"]), "revision_url": revision_url(a["revid"]),
                "disambiguation": a["disambiguation"], "subject_noun": head, "subject_nouns": nouns, "topic": None,
                "n_paragraphs": len(pars), "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        articles[a["title"]] = meta
        append_jsonl(RAW / "articles.jsonl", meta)
    return articles[a["title"]], pars


def harvest(meta, pars, query):
    kept = 0
    if not meta or meta.get("disambiguation"):
        return 0
    for par in pars:
        if kept >= bcfg["max_paragraphs_per_article"]:
            break
        n = len(par["text"])
        if n < cfg["collection"]["min_paragraph_chars"] or n > cfg["collection"]["max_paragraph_chars"]:
            continue
        pid = f"enwiki-{meta['pageid']}-r{meta['revid']}-p{par['paragraph_index']:03d}"
        h = sha1(par["text"])
        if pid in pool_ids or h in pool_hashes:
            continue
        hits = [t for t in lex.find(par["text"]) if quota.get((t.category, t.predicate), 0) > 0 and plausible(par, t)]
        if not hits:
            continue
        best = max(hits, key=lambda t: quota[(t.category, t.predicate)])
        tps = []
        for t in hits:
            k = (t.category, t.predicate)
            if quota.get(k, 0) > 0:
                quota[k] -= 1
                tps.append({"category": t.category, "predicate": t.predicate})
        rec = {"paragraph_id": pid, "primary_category": best.category, "topic": None,
               "article_title": meta["title"], "pageid": meta["pageid"], "revid": meta["revid"],
               "article_qid": meta["qid"], "url": meta["url"], "revision_url": meta["revision_url"],
               "section": par["section"], "section_path": par["section_path"], "paragraph_index": par["paragraph_index"],
               "text": par["text"], "html": par["html"], "links": par["links"], "text_sha1": h,
               "n_chars": n, "collection_query": query, "collection_mode": "predicate_balance",
               "target_predicates": tps, "retrieved_at": meta["retrieved_at"],
               "license": "CC BY-SA 4.0 (Wikipedia contributors)"}
        append_jsonl(RAW / best.category / "paragraphs.jsonl", rec)
        pool_ids.add(pid)
        pool_hashes.add(h)
        kept += 1
    return kept


def remaining():
    return sum(v for v in quota.values() if v > 0)


# 1) cached articles: no API call (cache hits only)
done_titles = {r["title"] for r in read_jsonl(BAL / "processed_titles.jsonl")}
n0 = client.n_requests
k_cache = 0
for title in sorted(articles):
    if f"cache:{title}" in done_titles:
        continue
    if client._cache_get(f"parse:{title}") is None:
        continue
    meta, pars = get_article(title)
    k_cache += harvest(meta, pars, "rescan_of_cached_article")
    append_jsonl(BAL / "processed_titles.jsonl", {"title": f"cache:{title}"})
log.info("cache re-scan: %d paragraphs kept, %d API requests, remaining quota %d", k_cache, client.n_requests - n0, remaining())

# 2) candidate articles found for deficit predicates, round-robin over predicates
if not args.cache_only:
    cands = defaultdict(list)
    for c in read_jsonl(BAL / "candidates.jsonl"):
        if c["title"] not in done_titles and c["title"] not in articles:
            cands[(c["category"], c["predicate"])].append(c)
    budget = args.max_fetches or bcfg["max_article_fetches"]
    fetched = 0
    k_new = 0
    while fetched < budget and remaining() > 0:
        live = [k for k, v in cands.items() if v and quota.get(k, 0) > 0]
        if not live:
            break
        for k in sorted(live, key=lambda k: -quota[k]):
            if not cands[k] or quota.get(k, 0) <= 0:
                continue
            c = cands[k].pop(0)
            if c["title"] in done_titles:
                continue
            done_titles.add(c["title"])
            try:
                meta, pars = get_article(c["title"])
            except Exception as ex:
                log.warning("parse failed %s: %s", c["title"], ex)
                continue
            fetched += 1
            got = harvest(meta, pars, c["query"])
            k_new += got
            append_jsonl(BAL / "processed_titles.jsonl", {"title": c["title"], "for": k[1], "kept": got})
            if fetched % 100 == 0:
                log.info("fetched %d, kept %d, remaining quota %d", fetched, k_new, remaining())
            if fetched >= budget:
                break
    log.info("fetched %d articles, kept %d paragraphs; remaining quota %d", fetched, k_new, remaining())
left = {f"{k[1]}": v for k, v in quota.items() if v > 0}
log.info("quotas not filled (paragraphs): %s", left)
