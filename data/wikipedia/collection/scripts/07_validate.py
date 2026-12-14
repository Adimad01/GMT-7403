"""Step 7 - validation and final datasets.

Checks per relation (errors reject, warnings qualify):
  category   trigger pattern belongs to the category; metric has number+unit;
             arguments are spatial entities (Wikidata) or unresolved names
  support    subject and object explicitly present in the same sentence as the
             trigger (implicit subjects are rejected); evidence span = exact slice
  text       mention offsets reproduce the surface form; quantity text in text
  identity   subject and object are different entities
  links      Wikidata status, OSM status, OSM type compatibility, P625-OSM distance (warnings)
  duplicate  same (paragraph, subject, predicate, object, object2, quantity) kept once
Also informative (never rejecting): geometric agreement of cardinal / distance /
within relations, and agreement of metric values with Wikidata measures.
Paragraphs: exact duplicates (text hash) and near-duplicates (5-gram Jaccard >= 0.8)
are removed; a paragraph is final if it has >= 1 accepted relation of its
primary category.

Outputs: data/final/*, data/processed/relations_validated.jsonl
"""
import argparse
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, FINAL, PROCESSED, RAW, get_logger, load_config, read_jsonl, write_csv, write_jsonl
from spatialcorpus.geo import from_geojson
from spatialcorpus.lexicon import Lexicon
from spatialcorpus.validation import Validator, geometric_agreement, jaccard, shingles, wikidata_measure_agreement

ap = argparse.ArgumentParser()
ap.add_argument("--max-per-category", type=int, default=None, help="optional cap of final paragraphs per category")
args = ap.parse_args()

cfg = load_config()
log = get_logger("07_validate")
lex = Lexicon()
val = Validator(lex)
pars = {p["paragraph_id"]: p for c in CATEGORIES for p in read_jsonl(RAW / c / "paragraphs.jsonl")}
mentions = list(read_jsonl(PROCESSED / "mentions_resolved.jsonl"))
mindex = {m["mention_id"]: m for m in mentions}
rels = list(read_jsonl(PROCESSED / "relations_candidates.jsonl"))
entities = {e["entity_id"]: e for e in read_jsonl(PROCESSED / "entities.jsonl")}
wd = {e["qid"]: e for e in read_jsonl(PROCESSED / "wikidata_entities.jsonl")}
geoms = {g["osm_key"]: g for g in read_jsonl(PROCESSED / "osm_geometries.jsonl")}
entity_osm = {k: v["osm"] for k, v in entities.items()}


def geom_of(qid):
    o = entity_osm.get(qid) or {}
    g = geoms.get(o.get("osm_key"))
    if g and g.get("geometry") and g["geometry_kind"] != "bbox_only":
        try:
            return from_geojson(g["geometry"])
        except Exception:
            return None
    return None


# ---------------------------------------------------------- paragraph duplicates
dup_par = {}
seen_hash = {}
sh = {}
order = sorted(pars.values(), key=lambda p: (CATEGORIES.index(p["primary_category"]), p["paragraph_id"]))
for p in order:
    if p["text_sha1"] in seen_hash:
        dup_par[p["paragraph_id"]] = f"exact_duplicate_of:{seen_hash[p['text_sha1']]}"
        continue
    seen_hash[p["text_sha1"]] = p["paragraph_id"]
    s = shingles(p["text"])
    for pid2, s2 in sh.items():
        if jaccard(s, s2) >= 0.8:
            dup_par[p["paragraph_id"]] = f"near_duplicate_of:{pid2}"
            break
    else:
        sh[p["paragraph_id"]] = s

# ---------------------------------------------------------- relation checks
seen_rel = set()
for r in rels:
    text = pars[r["paragraph_id"]]["text"]
    errors, warnings = val.check(r, text, mindex, wd, entity_osm)
    key = (r["paragraph_id"], (r.get("subject") or {}).get("qid") or (r.get("subject") or {}).get("mention_id"), r["predicate"],
           (r.get("object") or {}).get("qid") or (r.get("object") or {}).get("mention_id"),
           (r.get("object2") or {}).get("qid"), (r.get("quantity") or {}).get("value"))
    if not errors:
        if key in seen_rel:
            errors.append("duplicate:relation")
        seen_rel.add(key)
    if r["paragraph_id"] in dup_par:
        errors.append("duplicate:paragraph")
    sq = (r.get("subject") or {}).get("qid")
    oq = (r.get("object") or {}).get("qid")
    r["geometric_agreement"] = None
    r["wikidata_measure_agreement"] = None
    if not errors:
        try:
            r["geometric_agreement"] = geometric_agreement(r, wd.get(sq), wd.get(oq), geom_of(sq), geom_of(oq))
        except Exception as ex:
            r["geometric_agreement"] = {"error": str(ex)[:100]}
        if r["category"] == "metric" and r.get("quantity") and not r.get("object"):
            r["wikidata_measure_agreement"] = wikidata_measure_agreement(r["predicate"], r["quantity"], wd.get(sq))
    r["errors"] = errors
    r["warnings"] = sorted(set(warnings))
    r["status"] = "accepted" if not errors else "rejected"
    sup = "explicit"
    if any("coreference_argument" in w for w in warnings):
        sup = "coreference"
    r["support"] = sup if not errors else None
    r["triple"] = [
        (r.get("subject") or {}).get("surface"), r["predicate"],
        (r.get("object") or {}).get("surface") if r.get("object") else (r.get("quantity") or {}).get("text"),
    ] + ([r["object2"]["surface"]] if r.get("object2") else [])
write_jsonl(PROCESSED / "relations_validated.jsonl", rels)

# ---------------------------------------------------------- final selection
acc = [r for r in rels if r["status"] == "accepted"]
by_par = defaultdict(list)
for r in acc:
    by_par[r["paragraph_id"]].append(r)
final_pids = []
per_cat = Counter()
for p in order:
    pid = p["paragraph_id"]
    if pid in dup_par:
        continue
    tps = {(t["category"], t["predicate"]) for t in p.get("target_predicates", [])}
    ok = (any((r["category"], r["predicate"]) in tps for r in by_par.get(pid, [])) if tps
          else any(r["category"] == p["primary_category"] for r in by_par.get(pid, [])))
    if ok:
        if args.max_per_category and per_cat[p["primary_category"]] >= args.max_per_category:
            continue
        final_pids.append(pid)
        per_cat[p["primary_category"]] += 1
fset = set(final_pids)
final_rels = [r for r in acc if r["paragraph_id"] in fset]
used_mentions = {m for r in final_rels for k in ("subject", "object", "object2") if r.get(k) for m in [r[k]["mention_id"]]}
# roles are recomputed from the ACCEPTED relations only
roles = defaultdict(set)
for r in final_rels:
    if r.get("subject"):
        roles[r["subject"]["mention_id"]].add("subject")
    for k in ("object", "object2"):
        if r.get(k):
            roles[r[k]["mention_id"]].add(r["object_role"])
final_mentions = []
for m in mentions:
    if m["paragraph_id"] in fset:
        m = dict(m)
        m["roles"] = sorted(roles.get(m["mention_id"], [])) or ["unassigned"]
        final_mentions.append(m)
used_entities = {m["entity_id"] for m in final_mentions if m["mention_id"] in used_mentions or m.get("is_spatial")}
ent_roles = defaultdict(set)
for m in final_mentions:
    ent_roles[m["entity_id"]] |= set(m["roles"]) - {"unassigned"}
final_entities = [{**e, "roles": sorted(ent_roles.get(k, set()))} for k, e in entities.items() if k in used_entities]

# paragraph records
FINAL.mkdir(parents=True, exist_ok=True)
TOPIC_OF_TYPE = {"settlement": "city", "river": "river", "lake": "lake", "sea_water": "lake", "mountain": "mountain",
                 "road": "road", "landmark": "landmark", "admin_region": "region", "protected_area": "region",
                 "island": "region", "landform": "region", "boundary": "region"}
prec = []
for pid in final_pids:
    p = dict(pars[pid])
    if not p.get("topic"):
        p["topic"] = TOPIC_OF_TYPE.get((wd.get(p.get("article_qid")) or {}).get("coarse_type"), "other")
        p["topic_source"] = "wikidata_type_of_article"
    cats = sorted({r["category"] for r in by_par[pid]}, key=CATEGORIES.index)
    prec.append({**{k: p[k] for k in ("paragraph_id", "primary_category", "topic", "article_title", "pageid", "revid",
                                     "article_qid", "url", "revision_url", "section", "section_path", "paragraph_index",
                                     "text", "text_sha1", "n_chars", "collection_query", "retrieved_at", "license")},
                 "topic_source": p.get("topic_source", "search_infobox_template"),
                 "collection_mode": p.get("collection_mode", "category_search"),
                 "target_predicates": p.get("target_predicates"),
                 "categories_present": cats, "n_relations": len(by_par[pid]),
                 "n_relations_primary": sum(1 for r in by_par[pid] if r["category"] == p["primary_category"]),
                 "html": p["html"]})
write_jsonl(FINAL / "paragraphs.jsonl", prec)
write_csv(FINAL / "paragraphs.csv", [{k: v for k, v in r.items() if k != "html"} for r in prec])

rel_cols = ["relation_id", "paragraph_id", "category", "predicate", "triple", "subject", "object", "object2", "quantity",
            "object_role", "trigger", "evidence", "sentence", "pattern_id", "subject_source", "reversed", "composite_of",
            "qualifier", "support", "warnings", "geometric_agreement", "wikidata_measure_agreement", "primary_category"]
write_jsonl(FINAL / "relations.jsonl", [{k: r.get(k) for k in rel_cols} for r in final_rels])
flat = []
for r in final_rels:
    s, o, o2, q = r.get("subject") or {}, r.get("object") or {}, r.get("object2") or {}, r.get("quantity") or {}
    flat.append({"relation_id": r["relation_id"], "paragraph_id": r["paragraph_id"], "category": r["category"],
                 "predicate": r["predicate"], "subject": s.get("surface"), "subject_qid": s.get("qid"),
                 "subject_mention_id": s.get("mention_id"), "object": o.get("surface"), "object_qid": o.get("qid"),
                 "object_mention_id": o.get("mention_id"), "object2": o2.get("surface"), "object2_qid": o2.get("qid"),
                 "quantity_value": q.get("value"), "quantity_unit": q.get("unit"), "trigger": r["trigger"]["text"],
                 "evidence_start": r["evidence"]["start"], "evidence_end": r["evidence"]["end"], "evidence": r["evidence"]["text"],
                 "pattern_id": r["pattern_id"], "subject_source": r.get("subject_source"), "support": r["support"],
                 "warnings": ";".join(r["warnings"]),
                 "geometric_agreement": (r.get("geometric_agreement") or {}).get("agrees") if isinstance(r.get("geometric_agreement"), dict) else None})
write_csv(FINAL / "relations.csv", flat)
write_jsonl(FINAL / "mentions.jsonl", final_mentions)
write_csv(FINAL / "mentions.csv", [{**{k: v for k, v in m.items() if k != "wikidata_link"},
                                    "wd_method": m["wikidata_link"]["method"], "wd_confidence": m["wikidata_link"]["confidence"],
                                    "wd_status": m["wikidata_link"]["status"]} for m in final_mentions])
write_jsonl(FINAL / "entities.jsonl", final_entities)
write_csv(FINAL / "entities.csv", [{
    "entity_id": e["entity_id"], "qid": e["qid"], "label": e["label"], "coarse_type": e["coarse_type"], "is_spatial": e["is_spatial"],
    "description": (e.get("wikidata") or {}).get("description"), "wikidata_url": (e.get("wikidata") or {}).get("url"),
    "instance_of": "; ".join(v.get("label") or v["id"] for v in (e.get("wikidata") or {}).get("P31", [])),
    "located_in_admin": "; ".join(v.get("label") or v["id"] for v in (e.get("wikidata") or {}).get("P131_located_in_admin", [])),
    "country": "; ".join(v.get("label") or v["id"] for v in (e.get("wikidata") or {}).get("P17_country", [])),
    "lat": ((e.get("wikidata") or {}).get("P625_coordinates") or [{}])[0].get("lat"),
    "lon": ((e.get("wikidata") or {}).get("P625_coordinates") or [{}])[0].get("lon"),
    "osm_status": e["osm"].get("status"), "osm_method": e["osm"].get("method"), "osm_confidence": e["osm"].get("confidence"),
    "osm_key": e["osm"].get("osm_key"), "osm_url": e["osm"].get("url"), "osm_name": e["osm"].get("name"),
    "osm_type": e["osm"].get("osm_coarse_type"), "osm_geometry_kind": e["osm"].get("geometry_kind"),
    "osm_type_compatible": (e["osm"].get("coherence") or {}).get("type_compatible"),
    "osm_distance_km": (e["osm"].get("coherence") or {}).get("distance_p625_to_geometry_km"),
    "osm_distance_status": (e["osm"].get("coherence") or {}).get("distance_status"),
    "n_mentions": e["n_mentions"], "n_paragraphs": e["n_paragraphs"], "roles": ";".join(e["roles"])} for e in final_entities])
okeys = {e["osm"].get("osm_key") for e in final_entities if e["osm"].get("osm_key")}
write_jsonl(FINAL / "osm_geometries.jsonl", [g for k, g in geoms.items() if k in okeys])

# per-category self-contained files
ments_by_par = defaultdict(list)
for m in final_mentions:
    ments_by_par[m["paragraph_id"]].append(m)
for cat in CATEGORIES:
    recs = []
    for p in prec:
        if p["primary_category"] != cat:
            continue
        pm = ments_by_par[p["paragraph_id"]]
        recs.append({**{k: v for k, v in p.items() if k != "html"},
                     "entities": [m for m in pm if m["roles"] != ["unassigned"] or m.get("is_spatial")],
                     "relations": [{k: r.get(k) for k in rel_cols} for r in by_par[p["paragraph_id"]]]})
    write_jsonl(FINAL / "by_category" / f"{cat}.jsonl", recs)

# source manifest (to reproduce exactly the same revisions)
write_csv(FINAL / "source_manifest.csv", [{k: p[k] for k in ("paragraph_id", "primary_category", "topic", "article_title", "pageid",
                                                             "revid", "paragraph_index", "section", "text_sha1", "url", "revision_url",
                                                             "collection_query")} for p in prec])
log.info("relations accepted=%d rejected=%d ; final paragraphs=%d per category=%s ; duplicates removed=%d",
         len(acc), len(rels) - len(acc), len(prec), dict(per_cat), len(dup_par))
