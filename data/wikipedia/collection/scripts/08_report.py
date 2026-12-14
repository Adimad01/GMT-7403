"""Step 8 - reports: collection_summary.md, category_statistics.csv, data_quality_report.md."""
import json
import time
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, FINAL, LOGS, PROCESSED, RAW, REPORTS, load_config, read_jsonl, write_csv

cfg = load_config()
REPORTS.mkdir(exist_ok=True)
pars = list(read_jsonl(FINAL / "paragraphs.jsonl"))
rels = list(read_jsonl(FINAL / "relations.jsonl"))
ments = list(read_jsonl(FINAL / "mentions.jsonl"))
ents = {e["entity_id"]: e for e in read_jsonl(FINAL / "entities.jsonl")}
allrels = list(read_jsonl(PROCESSED / "relations_validated.jsonl"))
pool = {c: list(read_jsonl(RAW / c / "paragraphs.jsonl")) for c in CATEGORIES}
cands = {c: list(read_jsonl(RAW / c / "candidates.jsonl")) for c in CATEGORIES}
proc = {c: list(read_jsonl(RAW / c / "processed_titles.jsonl")) for c in CATEGORIES}
qdone = {c: list(read_jsonl(RAW / c / "queries_done.jsonl")) for c in CATEGORIES}
target = cfg["collection"]["final_target_per_category"]
pid2cat = {p["paragraph_id"]: p["primary_category"] for p in pars}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


rows = []
for c in CATEGORIES:
    P = [p for p in pars if p["primary_category"] == c]
    pids = {p["paragraph_id"] for p in P}
    R = [r for r in rels if r["paragraph_id"] in pids]
    Rc = [r for r in rels if r["category"] == c]
    M = [m for m in ments if m["paragraph_id"] in pids]
    E = {m["entity_id"] for m in M if m.get("is_spatial") or m["roles"] != ["unassigned"]}
    Eq = {e for e in E if not e.startswith("UNRESOLVED")}
    arg_m = [m for m in M if m["roles"] != ["unassigned"]]
    wd_ok = sum(1 for m in arg_m if m["wikidata_link"]["status"] == "verified")
    wd_amb = sum(1 for m in arg_m if m["wikidata_link"]["status"] == "ambiguous")
    wd_unr = sum(1 for m in arg_m if m["wikidata_link"]["status"] == "unresolved")
    spatial_q = [e for e in Eq if ents.get(e, {}).get("is_spatial")]
    osm_ver = sum(1 for e in spatial_q if ents[e]["osm"].get("status") == "verified")
    osm_amb = sum(1 for e in spatial_q if ents[e]["osm"].get("status") == "ambiguous")
    pool_rel = [r for r in allrels if r["category"] == c]
    rows.append({
        "category": c, "final_paragraphs": len(P), "target": target, "target_met": len(P) >= target,
        "pool_paragraphs": len(pool[c]), "articles_examined": len(proc[c]), "search_queries": len(qdone[c]),
        "candidate_articles": len(cands[c]), "distinct_articles_final": len({p["article_title"] for p in P}),
        "topics": json.dumps(dict(Counter(p["topic"] for p in P))),
        "relations_in_final_paragraphs": len(R), "relations_of_category_all_final": len(Rc),
        "relations_of_category_primary_paragraphs": sum(1 for r in R if r["category"] == c),
        "predicates": json.dumps(dict(Counter(r["predicate"] for r in Rc).most_common())),
        "candidate_relations_category": len(pool_rel),
        "acceptance_rate_category": pct(sum(1 for r in pool_rel if r["status"] == "accepted"), len(pool_rel)),
        "unique_entities": len(E), "unique_qids": len(Eq),
        "argument_mentions": len(arg_m), "wikidata_verified_rate": pct(wd_ok, len(arg_m)),
        "wikidata_ambiguous": wd_amb, "wikidata_unresolved": wd_unr,
        "spatial_qids": len(spatial_q), "osm_verified_rate": pct(osm_ver, len(spatial_q)), "osm_ambiguous": osm_amb,
        "osm_unresolved": len(spatial_q) - osm_ver - osm_amb,
        "mean_paragraph_chars": round(sum(p["n_chars"] for p in P) / len(P)) if P else 0,
    })
write_csv(REPORTS / "category_statistics.csv", rows)

# ---------------------------------------------------------------- summary
all_e = list(ents.values())
sp = [e for e in all_e if e["qid"] and e.get("is_spatial")]
osm_st = Counter(e["osm"].get("status") for e in sp)
osm_meth = Counter(e["osm"].get("method") for e in sp if e["osm"].get("status") in ("verified", "ambiguous"))
wd_st = Counter(m["wikidata_link"]["status"] for m in ments if m["roles"] != ["unassigned"])
wd_meth = Counter(m["wikidata_link"]["method"] for m in ments if m["roles"] != ["unassigned"])
lines = [f"# Collection summary", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/08_report.py` from `data/final/`.", "",
         "## Totals", "",
         f"- Final paragraphs: **{len(pars)}** (complete, unedited Wikipedia paragraphs) from **{len({p['article_title'] for p in pars})}** articles",
         f"- Accepted relations in final paragraphs: **{len(rels)}** (all candidate paragraphs: {sum(1 for r in allrels if r['status'] == 'accepted')}; a paragraph is final only if it has an accepted relation of its primary category)",
         f"- Lead paragraphs: {sum(1 for p in pars if p['section'] == '(lead)')} ({pct(sum(1 for p in pars if p['section'] == '(lead)'), len(pars))}); other sections: {dict(Counter(p['section'] for p in pars if p['section'] != '(lead)').most_common(8))}",
         f"- Paragraph length (chars): mean {round(sum(p['n_chars'] for p in pars) / max(1, len(pars)))}, min {min(p['n_chars'] for p in pars)}, max {max(p['n_chars'] for p in pars)}",
         f"- Mentions: {len(ments)}; argument mentions (subject/object/reference): {sum(1 for m in ments if m['roles'] != ['unassigned'])}",
         f"- Unique entities: {len(all_e)} ({sum(1 for e in all_e if e['qid'])} with a QID, {sum(1 for e in all_e if not e['qid'])} unresolved names)",
         f"- Spatial QIDs: {len(sp)}; OSM link status: {dict(osm_st)}",
         f"- OSM methods (linked): {dict(osm_meth)}",
         f"- Wikidata link status of argument mentions: {dict(wd_st)}",
         f"- Wikidata link methods of argument mentions: {dict(wd_meth)}", "",
         "## Per category", "",
         "| category | final paragraphs | target met | articles | relations of the category (all final paragraphs) | unique entities | WD verified (args) | OSM verified (spatial QIDs) |",
         "|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['category']} | {r['final_paragraphs']} | {'yes' if r['target_met'] else 'NO'} | {r['distinct_articles_final']} | "
                 f"{r['relations_of_category_all_final']} | {r['unique_entities']} | {r['wikidata_verified_rate']} | {r['osm_verified_rate']} |")
lines += ["", "## Topics of final paragraphs (by primary category)", "", "| category | " + " | ".join(cfg["topics"]) + " |",
          "|---|" + "---|" * len(cfg["topics"])]
for c in CATEGORIES:
    cnt = Counter(p["topic"] for p in pars if p["primary_category"] == c)
    lines.append(f"| {c} | " + " | ".join(str(cnt.get(t, 0)) for t in cfg["topics"]) + " |")
lines += ["", "## Predicates per category (accepted relations, all final paragraphs)", ""]
for r in rows:
    lines.append(f"- **{r['category']}**: {r['predicates']}")
lines += ["", "## Categories below target", ""]
low = [r for r in rows if not r["target_met"]]
lines.append("None: every category reached the target." if not low else
             "\n".join(f"- {r['category']}: {r['final_paragraphs']} / {target} (see data_quality_report.md)" for r in low))
lines += ["", "## Files", "",
          "- `data/final/paragraphs.{jsonl,csv}`: paragraphs with provenance (title, URL, revid, section, index, stable id)",
          "- `data/final/relations.{jsonl,csv}`: accepted triples with category, evidence span, checks",
          "- `data/final/mentions.{jsonl,csv}`: entity mentions with offsets, role, type, Wikidata link",
          "- `data/final/entities.{jsonl,csv}`: canonical entities with Wikidata and OSM records",
          "- `data/final/osm_geometries.jsonl`: GeoJSON geometries of the OSM elements",
          "- `data/final/by_category/<category>.jsonl`: self-contained records (paragraph + entities + relations)",
          "- `data/final/source_manifest.csv`: revisions/paragraph indices to re-fetch exactly the same texts"]
(REPORTS / "collection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- quality
err = Counter(e.split(":")[0] + ":" + e.split(":")[1] for r in allrels for e in r["errors"])
warn = Counter(w for r in rels for w in r["warnings"])
geo = defaultdict(Counter)
for r in rels:
    g = r.get("geometric_agreement")
    if isinstance(g, dict) and "agrees" in g:
        geo[g["check"]][g["agrees"]] += 1
meas = Counter()
for r in rels:
    g = r.get("wikidata_measure_agreement")
    if g:
        meas[g["agrees_within_15pct"]] += 1
st = Counter(r["status"] for r in allrels)
supp = Counter(r["support"] for r in rels)
subjsrc = Counter((r.get("subject_source") or "").replace("reversed:", "") for r in rels)
unres = Counter(m["normalized_name"] for m in ments if m["wikidata_link"]["status"] == "unresolved" and m["roles"] != ["unassigned"])
amb = Counter((m["normalized_name"], m["wikidata_link"]["method"]) for m in ments if m["wikidata_link"]["status"] == "ambiguous" and m["roles"] != ["unassigned"])
osm_amb = [e for e in sp if e["osm"].get("status") == "ambiguous"]
osm_unr = [e for e in sp if e["osm"].get("status") == "unresolved"]
typ_mis = [e for e in sp if (e["osm"].get("coherence") or {}).get("type_compatible") is False]
dist_bad = Counter((e["osm"].get("coherence") or {}).get("distance_status") for e in sp if e["osm"].get("status") in ("verified", "ambiguous"))
fails = sum(1 for _ in read_jsonl(LOGS / "api_failures.jsonl"))
retries = sum(1 for _ in read_jsonl(LOGS / "api_retries.jsonl"))
issues = Counter(i for i, _ in {(r.get("issue"), r.get("qid")) for r in read_jsonl(LOGS / "linking_issues.jsonl")})  # unique QIDs per issue (the log is appended at every run)
audit = list(read_jsonl(REPORTS / "manual_audit.jsonl")) if (REPORTS / "manual_audit.jsonl").exists() else []

q = ["# Data quality report", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/08_report.py`.", "",
     "## Relation validation (all candidate relations of the pooled paragraphs)", "",
     f"- Candidate relations: {len(allrels)}; status: {dict(st)}",
     "- Rejection reasons (a relation can have several):", ""]
q += [f"  - `{k}`: {v}" for k, v in err.most_common()]
q += ["", "## Accepted relations in the final paragraphs", "",
      f"- Count: {len(rels)}; support: {dict(supp)}",
      f"- Subject attachment rule used: {dict(subjsrc)}",
      "- Warnings (qualify the linking, do not reject):", ""]
q += [f"  - `{k}`: {v}" for k, v in warn.most_common()]
q += ["", "### Geometric agreement (informative, text is the reference)", "",
      "Cardinal: bearing from the object's point to the subject's point within +/-67.5 deg of the stated direction. "
      "Distance: stated distance / point-to-point distance in [0.5, 2]. Within: subject point at most 1 km from the object polygon.", ""]
for k, v in geo.items():
    q.append(f"- {k}: agrees {v.get(True, 0)}, disagrees {v.get(False, 0)} ({pct(v.get(True, 0), sum(v.values()))} agreement)")
q.append(f"- Metric attributes vs Wikidata measure (P2043/P2046/P2044/P2048/P2049, within 15%): agrees {meas.get(True, 0)}, differs {meas.get(False, 0)}")
q += ["", "## Entity linking", "",
      f"- Argument mentions, Wikidata status: {dict(wd_st)}",
      f"- Spatial QIDs: {len(sp)}; OSM status {dict(osm_st)}; P625-to-geometry distance status of linked ones: {dict(dist_bad)}",
      f"- OSM type incompatible with Wikidata type: {len(typ_mis)}",
      f"- Linking issues logged (`logs/linking_issues.jsonl`, unique QIDs over all runs): {dict(issues)}", "",
      "### Most frequent unresolved argument names (no hyperlink / red link)", ""]
q += [f"- {n} ({c})" for n, c in unres.most_common(25)] or ["- none"]
q += ["", "### Ambiguous Wikidata links among arguments", ""]
q += [f"- {n} [{m}] ({c})" for (n, m), c in amb.most_common(25)] or ["- none"]
q += ["", "### OSM ambiguous (sample)", ""]
for e in osm_amb[:30]:
    coh = e["osm"].get("coherence") or {}
    q.append(f"- {e['qid']} {e['label']} ({e['coarse_type']}): {e['osm'].get('method')} {e['osm'].get('osm_key')} "
             f"({e['osm'].get('osm_coarse_type')}), type_ok={coh.get('type_compatible')}, distance={coh.get('distance_p625_to_geometry_km')} km")
q += ["", f"### OSM unresolved spatial entities: {len(osm_unr)} (by type: {dict(Counter(e['coarse_type'] for e in osm_unr).most_common())})", ""]
q += [f"- {e['qid']} {e['label']} ({e['coarse_type']}): {e['osm'].get('note')}" for e in osm_unr[:25]]
q += ["", "## Duplicates", "",
      f"- Paragraph duplicates removed (exact or 5-gram Jaccard >= 0.8): {len({r['paragraph_id'] for r in allrels if 'duplicate:paragraph' in r['errors']})}",
      f"- Duplicate relations removed: {sum(1 for r in allrels if 'duplicate:relation' in r['errors'])}",
      f"- Duplicate paragraph ids in final: {len(pars) - len({p['paragraph_id'] for p in pars})}; duplicate text hashes in final: {len(pars) - len({p['text_sha1'] for p in pars})}", "",
      "## API robustness", "", f"- Retries logged: {retries}; permanent failures: {fails} (`logs/api_retries.jsonl`, `logs/api_failures.jsonl`)", ""]
if audit:
    q += ["## Manual audit (sample)", "", "See `reports/manual_audit.csv` and `reports/manual_audit.md`.", ""]
    byc = defaultdict(Counter)
    for a in audit:
        byc[a["category"]][a["verdict"]] += 1
    q += ["| category | audited | correct | partially correct | wrong | precision (correct) |", "|---|---|---|---|---|---|"]
    for c in CATEGORIES:
        v = byc[c]
        n = sum(v.values())
        q.append(f"| {c} | {n} | {v['correct']} | {v['partial']} | {v['wrong']} | {pct(v['correct'], n)} |")
(REPORTS / "data_quality_report.md").write_text("\n".join(q) + "\n", encoding="utf-8")
print("reports written")
