"""Step 4 - Wikidata enrichment of every QID found in step 3 (and of article QIDs).

Collects label, aliases, description, P31, P131 and other parents (P17,
P706, P361, P206, P4552, P30), P625, OSM ids (P402, P10689, P11693),
measures (P2043, P2046, P2044, P2048, P2049) and the URL; then the labels and
P279 superclasses of the P31 classes and the labels of parent entities, to
compute a coarse spatial type. Resumable (QIDs already fetched are skipped).

Outputs: data/processed/wikidata_entities.jsonl, data/processed/wikidata_aux.jsonl
"""
import _bootstrap  # noqa: F401
from spatialcorpus.common import PROCESSED, append_jsonl, get_logger, load_config, read_jsonl, write_jsonl
from spatialcorpus.wikidata import coarse_type, fetch_entities, is_spatial, make_client

cfg = load_config()
log = get_logger("04_enrich_wikidata")
client = make_client(cfg)
ann = list(read_jsonl(PROCESSED / "paragraph_annotations.jsonl"))
qids = {m["qid"] for a in ann for m in a["mentions"] if m.get("qid")} | {a["article_qid"] for a in ann if a.get("article_qid")}

ENT = PROCESSED / "wikidata_entities_raw.jsonl"
AUX = PROCESSED / "wikidata_aux.jsonl"
have = {r["qid"] for r in read_jsonl(ENT)}
todo = sorted(qids - have)
log.info("entities: %d needed, %d cached, %d to fetch", len(qids), len(have), len(todo))
for i in range(0, len(todo), 100):
    for r in fetch_entities(client, cfg, todo[i:i + 100]):
        append_jsonl(ENT, r)
    log.info("fetched %d/%d", min(i + 100, len(todo)), len(todo))
ents = {r["qid"]: r for r in read_jsonl(ENT)}

# auxiliary items: P31 classes (+ their P279), parent entities (labels only needed)
aux = {r["qid"]: r for r in read_jsonl(AUX)}
def need_aux(ids):
    t = sorted(set(ids) - set(aux) - set(ents))
    for i in range(0, len(t), 100):
        for r in fetch_entities(client, cfg, t[i:i + 100], props_mode="class"):
            slim = {"qid": r["qid"], "label": r.get("label"), "P279": r.get("P279", [])}
            aux[r["qid"]] = slim
            append_jsonl(AUX, slim)
        log.info("aux fetched %d/%d", min(i + 100, len(t)), len(t))
classes = {v["id"] for e in ents.values() for v in e.get("P31", [])}
parents = {v["id"] for e in ents.values() for p in ("P131", "P17", "P706", "P361", "P206", "P4552", "P30") for v in e.get(p, [])}
need_aux(classes | parents)
supers = {s["id"] for c in classes for s in aux.get(c, {}).get("P279", [])}
need_aux(supers)

lookup = {**{k: {"label": v.get("label"), "P279": v.get("P279", [])} for k, v in ents.items()}, **aux}
out = []
for q, e in ents.items():
    t, labels = coarse_type(e, lookup)
    e = dict(e)
    e["instance_of_labels"] = labels
    e["coarse_type"] = t
    e["is_spatial"] = is_spatial(e, t) and not e.get("missing")
    for p in ("P131", "P17", "P706", "P361", "P206", "P4552", "P30"):
        for v in e.get(p, []):
            v["label"] = lookup.get(v["id"], {}).get("label")
    for v in e.get("P31", []):
        v["label"] = lookup.get(v["id"], {}).get("label")
    out.append(e)
write_jsonl(PROCESSED / "wikidata_entities.jsonl", out)
from collections import Counter
log.info("types: %s", Counter(e["coarse_type"] for e in out).most_common())
log.info("requests=%d", client.n_requests)
