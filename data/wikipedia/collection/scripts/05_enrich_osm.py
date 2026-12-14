"""Step 5 - OpenStreetMap enrichment of spatial Wikidata entities.

Order of methods (never by name alone):
  1. Overpass: elements tagged wikidata=<QID>                 -> status verified
  2. Overpass: element ids given by Wikidata P402 / P10689 / P11693 -> verified
     (ambiguous if the element carries a different wikidata tag)
  3. Nominatim (relation arguments only): label search, accepted only if the
     result carries wikidata=<QID> (verified) or is within distance_ok_km of
     P625 with a compatible type and the same name (ambiguous = candidate)
Then the geometry of the chosen element is fetched (`out geom`); relations
whose bbox exceeds max_relation_bbox_deg2 keep their bbox only.
Lookup failures (API down) are recorded as status "failed" and retried on the
next run; "no_match" is only written after a successful query.

Outputs: data/processed/osm_lookup.jsonl, data/processed/osm_geometries.jsonl
"""
import argparse

import _bootstrap  # noqa: F401
from shapely import wkt as shapely_wkt
from shapely.geometry import Point, shape

from spatialcorpus.common import PROCESSED, append_jsonl, get_logger, load_config, log_event, read_jsonl, write_jsonl
from spatialcorpus.geo import bbox_geometry, distance_km, element_geometry, to_geojson
from spatialcorpus.osm import (Nominatim, Overpass, QLever, qlever_by_wikidata, qlever_wkt, bbox_area, by_ids, by_wikidata, choose_primary, geometries,
                               name_norm, osm_coarse_type, types_compatible)

ap = argparse.ArgumentParser()
ap.add_argument("--skip-nominatim", action="store_true")
args = ap.parse_args()

cfg = load_config()
ocfg = cfg["osm"]
log = get_logger("05_enrich_osm")
ents = {e["qid"]: e for e in read_jsonl(PROCESSED / "wikidata_entities.jsonl")}
spatial = sorted(q for q, e in ents.items() if e.get("is_spatial"))
ann = list(read_jsonl(PROCESSED / "paragraph_annotations.jsonl"))

# QIDs mentioned in a sentence that contains a trigger (potential relation arguments)
rel_args = set()
for a in ann:
    tsent = set()
    for t in a["triggers"]:
        for s, e in a["sentences"]:
            if s <= t["start"] < e:
                tsent.add((s, e))
    for m in a["mentions"]:
        if m.get("qid") and any(s <= m["start"] < e for s, e in tsent):
            rel_args.add(m["qid"])

LOOK = PROCESSED / "osm_lookup.jsonl"
look = {r["qid"]: r for r in read_jsonl(LOOK)}
op = Overpass(cfg)
ql = QLever(cfg)


def save(rec):
    look[rec["qid"]] = rec
    append_jsonl(LOOK, rec)


# ---- 1. wikidata tag
todo = [q for q in spatial if q not in look or look[q]["status"] == "failed"]
log.info("spatial entities %d, to look up by wikidata tag %d", len(spatial), len(todo))
B = ocfg["overpass_batch"]
for i in range(0, len(todo), B):
    chunk = todo[i:i + B]
    method = "overpass_wikidata_tag"
    try:
        res = by_wikidata(op, chunk)
    except Exception as ex:
        log.warning("overpass batch failed (%s); QLever fallback", ex)
        try:
            res = qlever_by_wikidata(ql, chunk)
            method = "qlever_osm_wikidata_tag"
        except Exception as ex2:
            log.warning("qlever batch failed: %s", ex2)
            for q in chunk:
                save({"qid": q, "status": "failed", "method": None, "candidates": []})
            continue
    for q in chunk:
        c = res[q]
        prim = choose_primary(c, ents[q].get("coarse_type"))
        save({"qid": q, "status": "matched" if c else "no_match", "method": method if c else None,
              "candidates": c, "primary": prim["osm_key"] if prim else None})
    log.info("wikidata-tag lookup %d/%d", min(i + B, len(todo)), len(todo))

# ---- 2. P402 / P10689 / P11693
PROP_T = {"P402": "relation", "P10689": "way", "P11693": "node"}
need = []
for q in spatial:
    r = look.get(q)
    if r and r["status"] == "no_match" and not r.get("p402_checked"):
        for p, t in PROP_T.items():
            for v in ents[q].get(p, []):
                try:
                    need.append((q, t, int(v["value"])))
                except (KeyError, ValueError):
                    pass
log.info("Wikidata OSM-id fallbacks: %d", len(need))
for i in range(0, len(need), B):
    chunk = need[i:i + B]
    try:
        els = {e["osm_key"]: e for e in by_ids(op, [(t, x) for _, t, x in chunk])}
    except Exception as ex:
        log.warning("overpass id batch failed: %s", ex)
        continue
    per_q = {}
    for q, t, x in chunk:
        el = els.get(f"{t}/{x}")
        if el:
            per_q.setdefault(q, []).append(el)
    for q in {q for q, _, _ in chunk}:
        c = per_q.get(q, [])
        prim = choose_primary(c, ents[q].get("coarse_type"))
        conflict = [e["osm_key"] for e in c if e.get("wikidata_tag") and e["wikidata_tag"] != q]
        rec = {"qid": q, "status": "matched" if c else "no_match", "method": "wikidata_osm_id_property" if c else None,
               "candidates": c, "primary": prim["osm_key"] if prim else None, "p402_checked": True,
               "conflicting_wikidata_tag": conflict or None}
        if conflict:
            log_event("linking_issues", qid=q, issue="osm element from P402 carries another wikidata tag", elements=conflict)
        save(rec)

# ---- 3. Nominatim fallback
if not args.skip_nominatim:
    nom = Nominatim(cfg)
    cand_q = [q for q in spatial if look.get(q, {}).get("status") == "no_match" and not look[q].get("nominatim_checked")
              and (q in rel_args or not ocfg["nominatim_only_relation_arguments"])]
    log.info("Nominatim fallback for %d entities", len(cand_q))
    for k, q in enumerate(cand_q):
        e = ents[q]
        rec = dict(look[q])
        rec["nominatim_checked"] = True
        if not e.get("label") or not e.get("P625"):
            rec["nominatim_note"] = "skipped: no label or no P625 to disambiguate"
            save(rec)
            continue
        try:
            res = nom.search(e["label"])
        except Exception as ex:
            log.warning("nominatim failed %s: %s", q, ex)
            continue
        best = None
        cands = []
        for r in res:
            tags = {r.get("category"): r.get("type")}
            tags.update(r.get("extratags") or {})
            otype = osm_coarse_type(tags)
            g = shape(r["geojson"]) if r.get("geojson") else Point(float(r["lon"]), float(r["lat"]))
            d = min(distance_km(c["lon"], c["lat"], g) for c in e["P625"])
            nm = (r.get("namedetails") or {}).get("name") or r.get("name")
            c = {"osm_type": r["osm_type"], "osm_id": r["osm_id"], "osm_key": f"{r['osm_type']}/{r['osm_id']}",
                 "url": f"https://www.openstreetmap.org/{r['osm_type']}/{r['osm_id']}", "name": nm,
                 "display_name": r.get("display_name"), "wikidata_tag": (r.get("extratags") or {}).get("wikidata"),
                 "osm_coarse_type": otype, "distance_to_p625_km": round(d, 3), "tags": tags, "geojson": r.get("geojson")}
            cands.append(c)
            if c["wikidata_tag"] == q:
                best = (c, "verified")
                break
            if (best is None and d <= ocfg["distance_ok_km"] and types_compatible(e.get("coarse_type"), otype) is not False
                    and name_norm(nm) in {name_norm(e["label"]), *map(name_norm, e.get("aliases", []))}):
                best = (c, "candidate")
        rec["nominatim_candidates"] = [{k2: v for k2, v in c.items() if k2 != "geojson"} for c in cands]
        if best:
            c, how = best
            rec.update({"status": "matched", "method": "nominatim_wikidata_tag" if how == "verified" else "nominatim_name_coordinates",
                        "candidates": [c], "primary": c["osm_key"], "nominatim_geojson": c["geojson"]})
            if how != "verified":
                log_event("linking_issues", qid=q, issue="OSM match by name+coordinates only (candidate, needs review)", osm=c["osm_key"])
        else:
            log_event("linking_issues", qid=q, issue="no OSM element found", label=e.get("label"))
        save(rec)
        if k % 50 == 0:
            log.info("nominatim %d/%d", k, len(cand_q))

# ---- 4. geometries
GEO = PROCESSED / "osm_geometries.jsonl"
have = {g["osm_key"] for g in read_jsonl(GEO)}
prims = {}
for q, r in look.items():
    if r.get("status") == "matched" and r.get("primary") and r["primary"] not in have:
        c = next((c for c in r["candidates"] if c["osm_key"] == r["primary"]), None)
        if c:
            prims[r["primary"]] = (c, r)
small, big = [], []
for key, (c, r) in prims.items():
    if r.get("nominatim_geojson"):
        g = shape(r["nominatim_geojson"])
        append_jsonl(GEO, {"osm_key": key, "geometry_kind": g.geom_type.lower(), "source": "nominatim_polygon_geojson (simplified 0.0005 deg)",
                           "geometry": r["nominatim_geojson"]})
    elif c["osm_type"] == "relation" and bbox_area(c.get("bounds")) > ocfg["max_relation_bbox_deg2"]:
        big.append((key, c))
    else:
        small.append(key)
for key, c in big:
    append_jsonl(GEO, {"osm_key": key, "geometry_kind": "bbox_only", "source": "overpass bounds (relation too large)",
                       "geometry": to_geojson(bbox_geometry(c["bounds"]))})
log.info("geometries to fetch: %d (bbox-only: %d)", len(small), len(big))
# Geometries: QLever osm2rdf WKT first (fast, same OSM element ids), Overpass `out geom`
# as fallback for elements QLever does not return.
GB = 50
missing = []
for i in range(0, len(small), GB):
    chunk = small[i:i + GB]
    try:
        wk = qlever_wkt(ql, chunk)
    except Exception as ex:
        log.warning("qlever wkt failed: %s", ex)
        wk = {}
    for k in chunk:
        w = wk.get(k)
        g = None
        if w:
            try:
                g = shapely_wkt.loads(w)
            except Exception:
                g = None
        if g is None or g.is_empty:
            missing.append(k)
            continue
        kind = g.geom_type.lower()
        bb = {"minlon": g.bounds[0], "minlat": g.bounds[1], "maxlon": g.bounds[2], "maxlat": g.bounds[3]}
        if k.startswith("relation/") and bbox_area(bb) > ocfg["max_relation_bbox_deg2"]:
            g, kind = g.envelope, "bbox_only"
        append_jsonl(GEO, {"osm_key": k, "geometry_kind": kind, "source": "qlever osm2rdf WKT", "geometry": to_geojson(g)})
    log.info("geometries (qlever) %d/%d", min(i + GB, len(small)), len(small))
log.info("geometries missing from QLever: %d -> Overpass", len(missing))
for i in range(0, len(missing), 15):
    chunk = missing[i:i + 15]
    ids = [(k.split("/")[0], int(k.split("/")[1])) for k in chunk]
    try:
        els = geometries(op, ids)
    except Exception as ex:
        log.warning("geometry batch failed: %s", ex)
        continue
    for k in chunk:
        el = els.get(k)
        if not el:
            continue
        try:
            g, kind = element_geometry(el)
        except Exception as ex:
            g, kind = None, f"error: {ex}"
        if g is None:
            c = prims[k][0]
            g, kind = bbox_geometry(c.get("bounds")), "bbox_only"
        append_jsonl(GEO, {"osm_key": k, "geometry_kind": kind, "source": "overpass out geom", "geometry": to_geojson(g)})

# compact rewrite of the lookup file (last record per QID wins)
write_jsonl(LOOK, look.values())
from collections import Counter
log.info("lookup status: %s ; methods: %s", Counter(r["status"] for r in look.values()), Counter(r.get("method") for r in look.values()))
