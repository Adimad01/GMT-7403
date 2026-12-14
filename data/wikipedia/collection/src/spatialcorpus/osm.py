"""OpenStreetMap enrichment: Overpass (wikidata tag, then P402/P10689/P11693), Nominatim fallback.

Usage policies: one request at a time, >= 2 s between Overpass calls,
>= 1.1 s between Nominatim calls, descriptive User-Agent, results cached on
disk (no repeated identical queries), exponential backoff on 429/5xx.
"""
from __future__ import annotations

import re

from .common import log_event
from .http import ApiClient, ApiError

# --------------------------------------------------------------- OSM typing
OSM_TYPE_RULES = [
    ("river", lambda t: t.get("waterway") in ("river", "stream", "canal", "brook", "tidal_channel", "ditch", "drain", "rapids")
                         or t.get("type") == "waterway"),
    ("lake", lambda t: t.get("natural") == "water" or "water" in t and t.get("water") not in ("river", "canal", "stream")
                        or t.get("landuse") == "reservoir"),
    ("sea_water", lambda t: t.get("natural") in ("bay", "strait", "sea") or t.get("place") in ("sea", "ocean")),
    ("mountain", lambda t: t.get("natural") in ("peak", "volcano", "hill", "ridge", "mountain_range", "saddle", "arete", "massif", "plateau")
                            or t.get("mountain_pass") == "yes"),
    ("island", lambda t: t.get("place") in ("island", "islet", "archipelago") or t.get("natural") == "island"),
    ("protected_area", lambda t: t.get("boundary") in ("protected_area", "national_park") or t.get("leisure") in ("park", "nature_reserve")),
    ("landform", lambda t: t.get("natural") in ("valley", "glacier", "beach", "cape", "peninsula", "cliff", "wood", "wetland",
                                                "cave_entrance", "gorge", "canyon", "dune", "plain", "spring", "heath", "desert")
                            or t.get("waterway") == "waterfall" or t.get("landuse") == "forest" or t.get("place") == "region" and t.get("natural")),
    ("road", lambda t: "highway" in t or t.get("route") in ("road", "railway", "train", "hiking") or t.get("type") == "route"
                        or t.get("railway") in ("rail", "light_rail", "subway", "narrow_gauge")),
    ("landmark", lambda t: any(k in t for k in ("building", "historic", "tourism", "man_made", "bridge", "amenity", "castle_type", "aeroway", "railway"))
                            or t.get("leisure") in ("stadium", "sports_centre") or t.get("waterway") == "dam"),
    ("settlement", lambda t: t.get("place") in ("city", "town", "village", "hamlet", "suburb", "neighbourhood", "quarter", "locality",
                                                "municipality", "isolated_dwelling", "borough", "city_block", "allotments", "farm")),
    ("admin_region", lambda t: t.get("boundary") in ("administrative", "political", "historic", "census")
                                or t.get("place") in ("state", "province", "region", "county", "district", "country", "municipality")),
]

COMPATIBLE = {
    "settlement": {"settlement", "admin_region"},
    "admin_region": {"admin_region", "settlement", "island"},
    "river": {"river"},
    "lake": {"lake", "sea_water"},
    "sea_water": {"sea_water", "lake"},
    "mountain": {"mountain", "landform", "protected_area"},
    "island": {"island", "admin_region", "landform"},
    "protected_area": {"protected_area", "landform", "admin_region"},
    "landform": {"landform", "mountain", "island", "protected_area", "lake", "river", "admin_region"},
    "road": {"road", "landmark"},
    "boundary": {"admin_region", "landform", "sea_water", "boundary"},
    "landmark": {"landmark", "road", "protected_area"},
}


def osm_coarse_type(tags: dict) -> str:
    for t, f in OSM_TYPE_RULES:
        try:
            if f(tags):
                return t
        except Exception:
            continue
    return "unknown"


def types_compatible(wd_type: str, osm_type: str) -> bool | None:
    if wd_type in (None, "unknown", "other_geo") or osm_type == "unknown":
        return None
    return osm_type in COMPATIBLE.get(wd_type, {wd_type})


def element_url(etype: str, eid: int) -> str:
    return f"https://www.openstreetmap.org/{etype}/{eid}"


# ------------------------------------------------------------------ clients
class Overpass:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.endpoints = list(cfg["osm"]["overpass_endpoints"])
        self.client = ApiClient("overpass", cfg, cfg["osm"]["overpass_min_interval_s"], cache=True)
        self.client.max_retries = 2  # per endpoint; endpoints are rotated below
        self.timeout = cfg["osm"]["overpass_timeout_s"]

    def query(self, ql: str, key: str):
        body = f"[out:json][timeout:{self.timeout}];{ql}"
        hit = self.client._cache_get(key)
        if hit is not None:
            return hit
        errors = []
        for rnd in range(1):
            for ep in self.endpoints:
                try:
                    res = self.client.request_json(ep, data={"data": body}, method="POST")
                    if res is not None and "elements" in res:
                        if res.get("remark") and "error" in res.get("remark", "").lower():
                            raise ApiError(res["remark"][:200])
                        self.client._cache_put(key, res)
                        # move the working endpoint to the front
                        self.endpoints.remove(ep)
                        self.endpoints.insert(0, ep)
                        return res
                except ApiError as ex:
                    errors.append(f"{ep}: {ex}")
        log_event("api_failures", service="overpass", query=body[:500], errors=errors[-3:])
        raise ApiError("all Overpass endpoints failed")


class Nominatim:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.client = ApiClient("nominatim", cfg, cfg["osm"]["nominatim_min_interval_s"], cache=True)

    def search(self, q: str) -> list[dict]:
        params = {"q": q, "format": "jsonv2", "limit": 5, "extratags": 1, "namedetails": 1,
                  "polygon_geojson": 1, "polygon_threshold": 0.0005}
        return self.client.request_json(self.cfg["osm"]["nominatim"], params=params, cache_key=f"nominatim:{q}") or []


# ---------------------------------------------------------------- lookups
def by_wikidata(op: Overpass, qids: list[str]) -> dict[str, list[dict]]:
    """Return {qid: [element summaries]} for elements carrying wikidata=<qid>."""
    stmts = "".join(f'nwr["wikidata"="{q}"];' for q in qids)
    res = op.query(f"({stmts});out tags bb;", key="wd:" + ",".join(sorted(qids)))
    out: dict[str, list[dict]] = {q: [] for q in qids}
    for el in res.get("elements", []):
        q = el.get("tags", {}).get("wikidata")
        if q in out:
            out[q].append(summarize(el))
    return out


def by_ids(op: Overpass, ids: list[tuple[str, int]]) -> list[dict]:
    parts = {"node": [], "way": [], "relation": []}
    for t, i in ids:
        parts[t].append(str(i))
    stmts = "".join(f"{t}(id:{','.join(v)});" for t, v in parts.items() if v)
    res = op.query(f"({stmts});out tags bb;", key="ids:" + stmts)
    return [summarize(el) for el in res.get("elements", [])]


def geometries(op: Overpass, ids: list[tuple[str, int]]) -> dict[str, dict]:
    parts = {"node": [], "way": [], "relation": []}
    for t, i in ids:
        parts[t].append(str(i))
    stmts = "".join(f"{t}(id:{','.join(v)});" for t, v in parts.items() if v)
    res = op.query(f"({stmts});out geom;", key="geom:" + stmts)
    return {f"{el['type']}/{el['id']}": el for el in res.get("elements", [])}


def summarize(el: dict) -> dict:
    tags = el.get("tags", {})
    b = el.get("bounds")
    if el["type"] == "node" and "lat" in el:
        b = {"minlat": el["lat"], "maxlat": el["lat"], "minlon": el["lon"], "maxlon": el["lon"]}
    names = {k: v for k, v in tags.items() if k == "name" or k.startswith("name:") and k[5:] in ("en", "fr", "de", "es", "it")
             or k in ("official_name", "alt_name", "int_name", "old_name")}
    return {"osm_type": el["type"], "osm_id": el["id"], "osm_key": f"{el['type']}/{el['id']}",
            "url": element_url(el["type"], el["id"]), "tags": tags, "names": names,
            "name": tags.get("name:en") or tags.get("name"), "wikidata_tag": tags.get("wikidata"),
            "osm_coarse_type": osm_coarse_type(tags), "bounds": b}


def bbox_area(b: dict | None) -> float:
    if not b:
        return 0.0
    return abs(b["maxlat"] - b["minlat"]) * abs(b["maxlon"] - b["minlon"])


def choose_primary(cands: list[dict], wd_type: str | None) -> dict | None:
    """Deterministic choice among several elements carrying the same wikidata tag:
    type-compatible first, then relation > way > node, then the largest bbox."""
    if not cands:
        return None
    order = {"relation": 0, "way": 1, "node": 2}
    def key(c):
        comp = types_compatible(wd_type, c["osm_coarse_type"])
        return (0 if comp else 1 if comp is None else 2, order[c["osm_type"]], -bbox_area(c["bounds"]), c["osm_id"])
    return sorted(cands, key=key)[0]


_NORM = re.compile(r"[^a-z0-9]+")


def name_norm(s: str | None) -> str:
    return _NORM.sub(" ", (s or "").lower()).strip()


# ----------------------------------------------------------- QLever fallback
# QLever (University of Freiburg) serves the OSM planet as RDF (osm2rdf) through
# SPARQL. It answers the same question as Overpass ("which elements carry
# wikidata=Q..."), and is used ONLY when every Overpass endpoint failed for a
# batch. Results are marked with method "qlever_osm_wikidata_tag".
OSMKEY = "https://www.openstreetmap.org/wiki/Key:"


class QLever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.url = cfg["osm"].get("qlever_endpoint", "https://qlever.dev/api/osm-planet")
        self.client = ApiClient("qlever", cfg, cfg["osm"].get("qlever_min_interval_s", 1.0), cache=True)

    def select(self, sparql: str, key: str) -> list[dict]:
        res = self.client.request_json(self.url, data={"query": sparql}, method="POST", cache_key="qlever:" + key)
        return (res or {}).get("results", {}).get("bindings", [])


def _uri_key(uri: str) -> tuple[str, int]:
    t, i = uri.rstrip("/").split("/")[-2:]
    return t, int(i)


def qlever_tags(ql: QLever, uris: list[str]) -> dict[str, dict]:
    vals = " ".join(f"<{u}>" for u in uris)
    q = (f"SELECT ?osm ?k ?v WHERE {{ VALUES ?osm {{ {vals} }} ?osm ?k ?v . "
         f"FILTER(STRSTARTS(STR(?k), \"{OSMKEY}\")) }}")
    out: dict[str, dict] = {u: {} for u in uris}
    for b in ql.select(q, "tags:" + ",".join(sorted(uris))):
        out.setdefault(b["osm"]["value"], {})[b["k"]["value"][len(OSMKEY):]] = b["v"]["value"]
    return out


def qlever_by_wikidata(ql: QLever, qids: list[str]) -> dict[str, list[dict]]:
    vals = " ".join(f'"{q}"' for q in qids)
    q = (f"PREFIX osmkey: <{OSMKEY}> SELECT ?osm ?q WHERE {{ VALUES ?q {{ {vals} }} ?osm osmkey:wikidata ?q . }}")
    rows = ql.select(q, "wd:" + ",".join(sorted(qids)))
    uris = sorted({b["osm"]["value"] for b in rows})
    tags = qlever_tags(ql, uris) if uris else {}
    out: dict[str, list[dict]] = {x: [] for x in qids}
    for b in rows:
        u, qq = b["osm"]["value"], b["q"]["value"]
        t, i = _uri_key(u)
        el = {"type": t, "id": i, "tags": tags.get(u, {})}
        out[qq].append(summarize(el))
    return out


def qlever_wkt(ql: QLever, keys: list[str]) -> dict[str, str]:
    vals = " ".join(f"<https://www.openstreetmap.org/{k}>" for k in keys)
    q = ("PREFIX geo: <http://www.opengis.net/ont/geosparql#> SELECT ?osm ?wkt WHERE { VALUES ?osm { "
         + vals + " } ?osm geo:hasGeometry/geo:asWKT ?wkt . }")
    out = {}
    for b in ql.select(q, "wkt:" + ",".join(sorted(keys))):
        t, i = _uri_key(b["osm"]["value"])
        out[f"{t}/{i}"] = b["wkt"]["value"]
    return out
