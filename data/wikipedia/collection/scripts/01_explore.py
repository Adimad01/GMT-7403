"""Step 1 - explorer: find candidate articles per category with the MediaWiki search API.

Query = exact trigger phrase (config search_phrases) + hastemplate:"<infobox>"
for every topic, so that candidates are spread over cities, rivers, lakes,
mountains, roads, landmarks and regions. Results go to
data/raw/<category>/candidates.jsonl (resumable: done queries are skipped).
"""
import argparse

import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, RAW, append_jsonl, get_logger, load_config, read_jsonl
from spatialcorpus.mediawiki import make_client, search

ap = argparse.ArgumentParser()
ap.add_argument("--categories", nargs="*", default=CATEGORIES)
ap.add_argument("--pilot", action="store_true", help="2 phrases x 1 template per topic")
ap.add_argument("--all-templates", action="store_true", help="use every infobox template of each topic")
ap.add_argument("--offset", type=int, default=0, help="search result offset (to go deeper on a later round)")
args = ap.parse_args()

cfg = load_config()
log = get_logger("01_explore")
client = make_client(cfg)
limit = cfg["mediawiki"]["search_limit"]

for cat in args.categories:
    out = RAW / cat / "candidates.jsonl"
    done = {(r["query"], r.get("offset", 0)) for r in read_jsonl(RAW / cat / "queries_done.jsonl")}
    seen = {r["title"] for r in read_jsonl(out)}
    phrases = cfg["search_phrases"][cat][:2] if args.pilot else cfg["search_phrases"][cat]
    n_new = 0
    for phrase in phrases:
        for topic, tspec in cfg["topics"].items():
            ntpl = 1 if args.pilot else (len(tspec["templates"]) if args.all_templates else cfg["collection"]["explorer_templates_per_topic"])
            for tpl in tspec["templates"][:ntpl]:
                q = f'{phrase} hastemplate:"{tpl}"'
                if (q, args.offset) in done:
                    continue
                try:
                    hits = search(client, cfg, q, limit, args.offset)
                except Exception as ex:
                    log.warning("search failed %s: %s", q, ex)
                    continue
                for rank, h in enumerate(hits):
                    if h["title"] in seen:
                        continue
                    seen.add(h["title"])
                    append_jsonl(out, {"category": cat, "topic": topic, "template": tpl, "phrase": phrase,
                                       "query": q, "offset": args.offset, "rank": rank + args.offset,
                                       "title": h["title"], "pageid": h["pageid"], "snippet": h.get("snippet")})
                    n_new += 1
                append_jsonl(RAW / cat / "queries_done.jsonl", {"query": q, "offset": args.offset, "hits": len(hits)})
    log.info("%s: %d new candidates (total %d)", cat, n_new, len(seen))
log.info("requests=%d cache_hits=%d", client.n_requests, client.n_cache_hits)
