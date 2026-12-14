"""MediaWiki Action API access (search, parse, title -> Wikidata QID)."""
from __future__ import annotations

from urllib.parse import quote

from .http import ApiClient


def make_client(cfg: dict) -> ApiClient:
    return ApiClient("mediawiki", cfg, cfg["mediawiki"]["min_interval_s"], cache=True)


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_,'-.:")


def revision_url(revid: int) -> str:
    return f"https://en.wikipedia.org/w/index.php?oldid={revid}"


def search(client: ApiClient, cfg: dict, query: str, limit: int, offset: int = 0) -> list[dict]:
    params = {
        "action": "query", "list": "search", "srsearch": query, "srnamespace": 0,
        "srlimit": limit, "sroffset": offset, "srprop": "snippet", "format": "json",
        "formatversion": 2, "maxlag": cfg["mediawiki"]["maxlag"],
    }
    res = client.request_json(cfg["mediawiki"]["api"], params=params, cache_key=f"search:{query}:{limit}:{offset}")
    return (res or {}).get("query", {}).get("search", [])


def parse_article(client: ApiClient, cfg: dict, title: str | None = None, oldid: int | None = None) -> dict | None:
    params = {
        "action": "parse", "prop": "text|revid|properties|displaytitle", "format": "json",
        "formatversion": 2, "redirects": 1, "disableeditsection": 1, "disabletoc": 1,
        "maxlag": cfg["mediawiki"]["maxlag"],
    }
    if oldid:
        params["oldid"] = oldid
        key = f"parse_oldid:{oldid}"
    else:
        params["page"] = title
        key = f"parse:{title}"
    res = client.request_json(cfg["mediawiki"]["api"], params=params, cache_key=key)
    if not res or "parse" not in res:
        return None
    p = res["parse"]
    props = p.get("properties", {})
    if isinstance(props, list):  # formatversion=1 shape
        props = {d["name"]: d.get("*") for d in props}
    return {
        "title": p["title"], "pageid": p["pageid"], "revid": p["revid"],
        "html": p["text"], "wikibase_item": props.get("wikibase_item"),
        "disambiguation": "disambiguation" in props,
    }


def resolve_titles(client: ApiClient, cfg: dict, titles: list[str]) -> dict[str, dict]:
    """Map each linked page title to its Wikidata item through pageprops (follows redirects)."""
    out: dict[str, dict] = {}
    batch = cfg["mediawiki"]["title_batch"]
    titles = sorted(set(t for t in titles if t))
    for i in range(0, len(titles), batch):
        chunk = titles[i:i + batch]
        params = {
            "action": "query", "titles": "|".join(chunk), "redirects": 1, "prop": "pageprops",
            "ppprop": "wikibase_item|disambiguation", "format": "json", "formatversion": 2,
            "maxlag": cfg["mediawiki"]["maxlag"],
        }
        res = client.request_json(cfg["mediawiki"]["api"], params=params, method="POST",
                                  data=None, cache_key="titles:" + "|".join(chunk)) or {}
        q = res.get("query", {})
        norm = {d["from"]: d["to"] for d in q.get("normalized", [])}
        redir = {d["from"]: d for d in q.get("redirects", [])}
        pages = {p["title"]: p for p in q.get("pages", [])}
        for t in chunk:
            cur = norm.get(t, t)
            frag = None
            via_redirect = False
            seen = 0
            while cur in redir and seen < 5:
                frag = redir[cur].get("tofragment") or frag
                cur = redir[cur]["to"]
                via_redirect = True
                seen += 1
            p = pages.get(cur, {})
            pp = p.get("pageprops", {})
            out[t] = {
                "link_title": t, "resolved_title": cur, "qid": pp.get("wikibase_item"),
                "missing": bool(p.get("missing")) or not p, "disambiguation": "disambiguation" in pp,
                "via_redirect": via_redirect, "redirect_fragment": frag,
            }
    return out
