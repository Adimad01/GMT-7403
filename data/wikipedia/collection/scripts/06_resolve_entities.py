"""Step 6 - entity resolution and relation assembly.

* marks each mention spatial / non-spatial from its Wikidata record;
* assembles (A, relation, B) triples from the triggers (src/spatialcorpus/relations.py);
* builds the canonical entity table (one entity per QID; unresolved names are
  NOT merged across paragraphs, since merging by name alone is not allowed);
* records, per mention, the Wikidata link (method, confidence, status) and,
  per entity, the OSM link with its coherence checks (type compatibility,
  distance between Wikidata P625 and the OSM geometry).

Outputs (data/processed/): mentions_resolved.jsonl, relations_candidates.jsonl,
entities.jsonl
"""
import re
from collections import defaultdict

import _bootstrap  # noqa: F401
from spatialcorpus.common import PROCESSED, RAW, CATEGORIES, get_logger, load_config, read_jsonl, write_jsonl, log_event
from spatialcorpus.geo import distance_km, from_geojson
from spatialcorpus.osm import types_compatible
from spatialcorpus.relations import Assembler, role_of_object
from spatialcorpus.lexicon import Trigger
from spatialcorpus.mentions import alias_self_mentions

cfg = load_config()
ocfg = cfg["osm"]
log = get_logger("06_resolve_entities")
ann = list(read_jsonl(PROCESSED / "paragraph_annotations.jsonl"))
pars = {p["paragraph_id"]: p for c in CATEGORIES for p in read_jsonl(RAW / c / "paragraphs.jsonl")}
ents = {e["qid"]: e for e in read_jsonl(PROCESSED / "wikidata_entities.jsonl")}
look = {r["qid"]: r for r in read_jsonl(PROCESSED / "osm_lookup.jsonl")}
geoms = {g["osm_key"]: g for g in read_jsonl(PROCESSED / "osm_geometries.jsonl")}

WD_CONF = {"same_article_hyperlink": 0.85, "hyperlink_pageprops": 0.95, "hyperlink_via_redirect": 0.9, "hyperlink_redirect_to_section": 0.6,
           "hyperlink_disambiguation_page": 0.2, "article_self_name": 0.9, "coreference_to_article_subject": 0.75,
           "pronoun_to_article_subject": 0.5}


def wikidata_link(m):
    k = m["kind"]
    q = m.get("qid")
    if k in ("red_link", "unlinked", "link_no_qid") or not q:
        why = {"red_link": "red link (article does not exist)", "unlinked": "name without hyperlink",
               "link_no_qid": "linked page has no Wikidata item"}.get(k, "no QID")
        return {"method": None, "confidence": 0.0, "status": "unresolved", "note": why}
    if k == "link":
        if m.get("disambiguation_page"):
            meth, st = "hyperlink_disambiguation_page", "ambiguous"
        elif m.get("redirect_fragment"):
            meth, st = "hyperlink_redirect_to_section", "ambiguous"
        elif m.get("propagated_from_article"):
            meth, st = "same_article_hyperlink", "verified"
        elif m.get("via_redirect"):
            meth, st = "hyperlink_via_redirect", "verified"
        else:
            meth, st = "hyperlink_pageprops", "verified"
    elif k == "self_name":
        meth, st = "article_self_name", "verified"
    elif k == "coreference":
        meth, st = "coreference_to_article_subject", "verified"
    else:
        meth, st = "pronoun_to_article_subject", "ambiguous"
    e = ents.get(q, {})
    if e.get("missing"):
        return {"method": meth, "confidence": 0.0, "status": "unresolved", "note": "QID missing on Wikidata"}
    return {"method": meth, "confidence": WD_CONF[meth], "status": st, "note": None}


def osm_link(q):
    e = ents.get(q)
    if not e or not e.get("is_spatial"):
        return {"status": "not_applicable", "method": None, "confidence": None}
    r = look.get(q)
    if not r or r["status"] in ("failed",):
        return {"status": "unresolved", "method": None, "confidence": 0.0, "note": "lookup failed or not run"}
    if r["status"] != "matched":
        note = r.get("nominatim_note") or "no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate"
        return {"status": "unresolved", "method": None, "confidence": 0.0, "note": note}
    prim = next(c for c in r["candidates"] if c["osm_key"] == r["primary"])
    g = geoms.get(r["primary"])
    geom = from_geojson(g["geometry"]) if g and g.get("geometry") else None
    tcomp = types_compatible(e.get("coarse_type"), prim["osm_coarse_type"])
    dist = None
    if geom is not None and e.get("P625"):
        try:
            dist = round(min(distance_km(c["lon"], c["lat"], geom) for c in e["P625"]), 3)
        except Exception:
            dist = None
    dstat = "not_checked" if dist is None else "ok" if dist <= ocfg["distance_ok_km"] else "warn" if dist <= ocfg["distance_warn_km"] else "fail"
    method = r["method"]
    if method == "nominatim_name_coordinates":
        status, conf = "ambiguous", 0.5
    elif r.get("conflicting_wikidata_tag"):
        status, conf = "ambiguous", 0.4
    elif dstat == "fail" or tcomp is False:
        status, conf = "ambiguous", 0.4
    else:
        status, conf = "verified", 0.95 if dstat == "ok" and tcomp else 0.8
    if status == "ambiguous" and method != "nominatim_name_coordinates":
        log_event("linking_issues", qid=q, issue="OSM match incoherent with Wikidata", type_compatible=tcomp,
                  distance_km=dist, osm=r["primary"])
    return {"status": status, "method": method, "confidence": conf, "osm_type": prim["osm_type"], "osm_id": prim["osm_id"],
            "osm_key": prim["osm_key"], "url": prim["url"], "name": prim.get("name"), "names": prim.get("names"),
            "tags": prim.get("tags"), "osm_coarse_type": prim["osm_coarse_type"],
            "geometry_kind": g["geometry_kind"] if g else None, "n_candidates": len(r["candidates"]),
            "other_candidates": [c["osm_key"] for c in r["candidates"] if c["osm_key"] != r["primary"]][:20],
            "coherence": {"type_compatible": tcomp, "distance_p625_to_geometry_km": dist, "distance_status": dstat}}


def norm_name(m):
    q = m.get("qid")
    if q and ents.get(q, {}).get("label"):
        return ents[q]["label"]
    s = re.sub(r"^(?:the|The)\s+", "", m["surface"]).strip()
    return m.get("resolved_title") or s


def guess_type_unlinked(surface):
    s = surface.lower()
    for t, rx in [("river", r"\b(river|creek|brook|stream)\b"), ("lake", r"\b(lake|loch|reservoir|pond)\b"),
                  ("mountain", r"\b(mount|mountain|peak|hill|mt)\b"), ("road", r"\b(road|street|avenue|highway|route)\b"),
                  ("landmark", r"\b(church|castle|bridge|tower|station|abbey|chapel)\b")]:
        if re.search(rx, s):
            return t
    return "unknown"


all_mentions, all_rels = [], []
entity_refs = defaultdict(lambda: {"mentions": 0, "paragraphs": set(), "surfaces": set(), "roles": set()})
for a in ann:
    p = pars[a["paragraph_id"]]
    for m in a["mentions"]:
        if m["kind"] == "link" and not m.get("qid"):
            m["kind"] = "link_no_qid"
        q = m.get("qid")
        m["is_spatial"] = ents.get(q, {}).get("is_spatial") if q else None
        if m["kind"] in ("self_name", "coreference", "pronoun") and q:
            m["is_spatial"] = ents.get(q, {}).get("is_spatial", True)
    aq = a.get("article_qid")
    if aq and aq in ents:
        names = [ents[aq].get("label")] + [x for x in ents[aq].get("aliases", []) if not x.isupper() or len(x) > 3]
        extra = alias_self_mentions(p, a["mentions"], names, aq, p["article_title"])
        for m in extra:
            m["is_spatial"] = ents[aq].get("is_spatial", True)
        a["mentions"] = sorted(a["mentions"] + extra, key=lambda m: m["start"])
    trigs = [Trigger(**t) for t in a["triggers"]]
    asm = Assembler(p, a["mentions"], [tuple(s) for s in a["sentences"]])
    rels = asm.build(trigs)
    mentions = asm.all_mentions()
    roles = defaultdict(set)
    for i, r in enumerate(rels):
        r["relation_id"] = f"{a['paragraph_id']}_r{i:02d}"
        r["paragraph_id"] = a["paragraph_id"]
        r["primary_category"] = a["primary_category"]
        if r.get("subject"):
            roles[r["subject"]["mention_id"]].add("subject")
        orole = role_of_object(r["predicate"])
        for k in ("object", "object2"):
            if r.get(k):
                roles[r[k]["mention_id"]].add(orole)
        r["object_role"] = orole
        # keep mention references light
        for k in ("subject", "object", "object2"):
            if r.get(k):
                mm = r[k]
                r[k] = {"mention_id": mm["mention_id"], "surface": mm["surface"], "start": mm["start"], "end": mm["end"],
                        "kind": mm["kind"], "qid": mm.get("qid"), "is_spatial": mm.get("is_spatial")}
        all_rels.append(r)
    for m in mentions:
        q = m.get("qid")
        e = ents.get(q, {}) if q else {}
        eid = q if q else f"UNRESOLVED:{a['paragraph_id']}:{re.sub(r'[^a-z0-9]+', '_', m['surface'].lower()).strip('_')}"
        rec = {"paragraph_id": a["paragraph_id"], "mention_id": m["mention_id"], "surface": m["surface"],
               "start": m["start"], "end": m["end"], "kind": m["kind"], "normalized_name": norm_name(m),
               "entity_id": eid, "qid": q, "entity_type": e.get("coarse_type") if q else guess_type_unlinked(m["surface"]),
               "is_spatial": m.get("is_spatial"), "roles": sorted(roles.get(m["mention_id"], [])) or ["unassigned"],
               "link_title": m.get("link_title"), "resolved_title": m.get("resolved_title"),
               "propagated_from_article": bool(m.get("propagated_from_article")),
               "wikidata_link": wikidata_link(m)}
        all_mentions.append(rec)
        er = entity_refs[eid]
        er["mentions"] += 1
        er["paragraphs"].add(a["paragraph_id"])
        er["surfaces"].add(m["surface"])
        er["roles"] |= roles.get(m["mention_id"], set())

entities = []
for eid, er in entity_refs.items():
    if eid.startswith("UNRESOLVED:"):
        ms = next(m for m in all_mentions if m["entity_id"] == eid)
        entities.append({"entity_id": eid, "qid": None, "label": ms["normalized_name"], "coarse_type": ms["entity_type"],
                         "is_spatial": None, "wikidata": None, "wikidata_status": "unresolved",
                         "osm": {"status": "unresolved", "method": None, "confidence": 0.0, "note": "no QID"},
                         "n_mentions": er["mentions"], "n_paragraphs": len(er["paragraphs"]),
                         "surface_forms": sorted(er["surfaces"]), "roles": sorted(er["roles"])})
        continue
    e = ents.get(eid, {})
    wd = {k: e.get(k) for k in ("qid", "url", "label", "description", "aliases", "enwiki", "instance_of_labels")}
    wd["P31"] = e.get("P31", [])
    for prop, name in cfg["wikidata"]["properties"].items():
        if prop in e and prop not in ("P31", "P279"):
            wd[f"{prop}_{name}"] = e[prop]
    entities.append({"entity_id": eid, "qid": eid, "label": e.get("label"), "coarse_type": e.get("coarse_type"),
                     "is_spatial": e.get("is_spatial"), "wikidata": wd,
                     "osm": osm_link(eid), "n_mentions": er["mentions"], "n_paragraphs": len(er["paragraphs"]),
                     "surface_forms": sorted(er["surfaces"]), "roles": sorted(er["roles"])})

write_jsonl(PROCESSED / "mentions_resolved.jsonl", all_mentions)
write_jsonl(PROCESSED / "relations_candidates.jsonl", all_rels)
write_jsonl(PROCESSED / "entities.jsonl", entities)
log.info("mentions=%d relations=%d (with both args: %d) entities=%d", len(all_mentions), len(all_rels),
         sum(1 for r in all_rels if r.get("subject") and (r.get("object") or r.get("quantity"))), len(entities))
