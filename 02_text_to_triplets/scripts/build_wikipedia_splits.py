"""Build the step-2 dataset for one relation family from the Wikipedia corpus.

    python3 02_text_to_triplets/scripts/build_wikipedia_splits.py --family topological

Writes 02_text_to_triplets/data/<family>/:

    corpus.csv                  every usable relation, one row each
    train.csv / val.csv / eval.csv
                                70 / 15 / 15, grouped by Wikipedia ARTICLE (no
                                article has rows in two splits, so a model cannot
                                meet the test paragraph's wording in training)
                                and stratified by predicate
    eval_manifest.json          the frozen test rows, with sha256 (as in phase 1)
    val_manifest.json           the same for the validation split
    fewshot_manifest.json       test row -> 3 demonstrations drawn from val.csv
    kg_{train,val,eval}.json    entity attributes ("with attributes" arm)

Row schema (same columns as phase 1, so the evaluation code is unchanged):
    source_entity, target_entity, corpus (the sentence), relation_label,
    ambiguity_level ("named" or "coreference" arguments), fact_id, plus provenance.

Attributes ("kg") are deliberately GEOMETRIC and TYPE facts only: OSM/Wikidata type,
centre, bounding box, extent. Administrative containment (Wikidata P131, "is in")
and Wikidata descriptions are left out because they often state the very relation
under test ("city in the Western Cape").
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
from pathlib import Path

STEP = Path(__file__).resolve().parents[1]
ROOT = STEP.parent
CORPUS = ROOT / "data" / "wikipedia" / "raw"
SPLIT_SEED = 20261214
DEMO_SEED = 42
SHOTS = 3
FRACTIONS = {"train": 0.70, "val": 0.15, "eval": 0.15}
NAMED = {"link", "self_name", "unlinked", "red_link"}


def jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def row_hash(r: dict) -> str:
    return hashlib.sha256("|".join(str(r[k]) for k in sorted(r)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ attributes
def _walk(coords):
    if isinstance(coords[0], (int, float)):
        yield coords
    else:
        for c in coords:
            yield from _walk(c)


def geom_facts(geom: dict | None) -> dict | None:
    if not geom:
        return None
    if "geometries" in geom:                  # GeometryCollection
        pts = [p for g in geom["geometries"] if g.get("coordinates") for p in _walk(g["coordinates"])]
    elif geom.get("coordinates"):
        pts = list(_walk(geom["coordinates"]))
    else:
        return None
    if not pts:
        return None
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    s, n, w, e = min(lats), max(lats), min(lons), max(lons)
    lat0 = (s + n) / 2
    ext = [round((n - s) * 111.32, 1), round((e - w) * 111.32 * math.cos(math.radians(lat0)), 1)]
    return {"lat": round(lat0, 4), "lon": round((w + e) / 2, 4),
            "bbox": [round(s, 4), round(w, 4), round(n, 4), round(e, 4)],
            "extent_km": ext if max(ext) > 0 else None}


def build_attributes(names_to_qid: dict[str, str | None]) -> dict[str, dict]:
    ents = {e["qid"]: e for e in jsonl(CORPUS / "entities.jsonl") if e.get("qid")}
    wanted_keys = {}
    for name, qid in names_to_qid.items():
        e = ents.get(qid) if qid else None
        osm = (e or {}).get("osm") or {}
        if osm.get("status") == "verified" and osm.get("osm_key"):
            wanted_keys[osm["osm_key"]] = None
    geoms = {}
    for g in jsonl(CORPUS / "osm_geometries.jsonl"):
        if g["osm_key"] in wanted_keys:
            f = geom_facts(g["geometry"])
            if f:
                f["geometry_kind"] = g.get("geometry_kind")
                geoms[g["osm_key"]] = f
    nodes = {}
    for name, qid in names_to_qid.items():
        e = ents.get(qid) if qid else None
        if not e:
            continue
        osm = e.get("osm") or {}
        node = {"name": name, "kind": e.get("coarse_type") or "place"}
        g = geoms.get(osm.get("osm_key")) if osm.get("status") == "verified" else None
        if g:
            node.update(g)
            node["source"] = "osm_geometry"
        nodes[name] = node
    return nodes


# ------------------------------------------------------------------ rows
def load_rows(family: str) -> list[dict]:
    paras = {p["paragraph_id"]: p for p in jsonl(CORPUS / "paragraphs.jsonl")}
    labels = {e["qid"]: e["label"] for e in jsonl(CORPUS / "entities.jsonl") if e.get("qid")}
    rows, seen = [], set()
    for r in jsonl(CORPUS / "relations.jsonl"):
        if r["category"] != family or not r.get("object"):
            continue
        p = paras[r["paragraph_id"]]
        s0, s1 = r["sentence"]["start"], r["sentence"]["end"]
        sentence = p["text"][s0:s1].strip()

        def name(arg):
            return labels.get(arg.get("qid")) or arg["surface"]
        subj, obj = name(r["subject"]), name(r["object"])
        if not sentence or subj == obj:
            continue
        key = (subj, r["predicate"], obj, sentence)
        if key in seen:                       # exact duplicate statement
            continue
        seen.add(key)
        named = r["subject"]["kind"] in NAMED and r["object"]["kind"] in NAMED
        rows.append({
            "source_entity": subj, "target_entity": obj, "corpus": sentence,
            "relation_label": r["predicate"],
            "ambiguity_level": "named" if named else "coreference",
            "relation_type": family,
            "subject_qid": r["subject"].get("qid") or "", "object_qid": r["object"].get("qid") or "",
            "trigger": r["trigger"]["text"], "pattern_id": r.get("pattern_id", ""),
            "relation_id": r["relation_id"], "paragraph_id": r["paragraph_id"],
            "pageid": str(p["pageid"]), "article_title": p["article_title"],
        })
    return rows


def split_by_article(rows: list[dict]) -> dict[str, list[dict]]:
    """Greedy grouped stratification: whole articles go to the split that most
    lacks their labels, so every predicate appears in all three splits."""
    by_article = collections.defaultdict(list)
    for r in rows:
        by_article[r["pageid"]].append(r)
    total = collections.Counter(r["relation_label"] for r in rows)
    target = {s: {l: total[l] * f for l in total} for s, f in FRACTIONS.items()}
    have = {s: collections.Counter() for s in FRACTIONS}
    size = {s: 0 for s in FRACTIONS}
    rng = random.Random(SPLIT_SEED)
    groups = list(by_article.values())
    rng.shuffle(groups)
    # rare labels first so they are placed while every split still has room
    rarity = lambda g: min(total[r["relation_label"]] for r in g)
    groups.sort(key=rarity)
    out = {s: [] for s in FRACTIONS}
    n = len(rows)
    for g in groups:
        labs = collections.Counter(r["relation_label"] for r in g)

        def deficit(s):
            # relative shortfall, so the small splits are not starved of rare labels
            lab_def = sum((target[s][l] - have[s][l]) / target[s][l] * c for l, c in labs.items())
            return lab_def + 0.01 * (FRACTIONS[s] * n - size[s]) / (FRACTIONS[s] * n)
        best = max(FRACTIONS, key=deficit)
        out[best].extend(g)
        have[best].update(labs)
        size[best] += len(g)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def manifest(family: str, split: str, rows: list[dict]) -> dict:
    fact = {}
    entries = []
    for i, r in enumerate(rows):
        k = (r["source_entity"], r["relation_label"], r["target_entity"])
        fid = fact.setdefault(k, f"f{len(fact):04d}")
        entries.append({"row_index": i, "fact_id": fid, "subject": r["source_entity"],
                        "target": r["target_entity"], "label": r["relation_label"],
                        "ambiguity_level": r["ambiguity_level"], "row_sha256": row_hash(r)})
    sha = hashlib.sha256("".join(e["row_sha256"] for e in entries).encode()).hexdigest()
    return {"domain": family, "source_csv": f"data/{family}/{split}.csv",
            "n_rows": len(entries), "n_unique_facts": len(fact),
            "manifest_sha256": sha,
            "ground_truth": "silver: predicate assigned by the corpus regex lexicon from the "
                            "trigger words, not computed from geometry",
            "rows": entries}


def fewshot(family: str, eval_rows, val_rows, man_sha: str, exclude=()) -> dict:
    by_label = collections.defaultdict(list)
    for i, r in enumerate(val_rows):
        if r["relation_label"] not in exclude:
            by_label[r["relation_label"]].append(i)
    labels = sorted(by_label)
    demos = {}
    for i, r in enumerate(eval_rows):
        rng = random.Random(f"{DEMO_SEED}|{family}|{i}")
        own = r["relation_label"]
        others = [l for l in labels if l != own]
        picks_labels = rng.sample(others, SHOTS - 1) + [rng.choice(labels)]
        idx = []
        for l in picks_labels:
            pool = [j for j in by_label[l] if j not in idx]
            idx.append(rng.choice(pool))
        demos[str(i)] = idx
    sha = hashlib.sha256(json.dumps(demos, sort_keys=True).encode()).hexdigest()
    return {"domain": family, "shots": SHOTS, "demo_csv": f"data/{family}/val.csv",
            "demo_split": "val",
            "selection_rule": "3 validation rows, RNG seeded from base seed 42, the family and the "
                              "row index; two carry labels other than the row's own, the third any label.",
            "eval_manifest_sha256": man_sha, "demo_map_sha256": sha, "demos": demos}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="topological")
    args = ap.parse_args()
    fam = args.family
    out = STEP / "data" / fam
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(fam)
    splits = split_by_article(rows)
    write_csv(out / "corpus.csv", rows)
    for s, rs in splits.items():
        write_csv(out / f"{s}.csv", rs)
    man = manifest(fam, "eval", splits["eval"])
    (out / "eval_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    (out / "val_manifest.json").write_text(
        json.dumps(manifest(fam, "val", splits["val"]), indent=1), encoding="utf-8")
    (out / "fewshot_manifest.json").write_text(
        json.dumps(fewshot(fam, splits["eval"], splits["val"], man["manifest_sha256"]), indent=1),
        encoding="utf-8")

    for s, rs in splits.items():
        names = {}
        for r in rs:
            names[r["source_entity"]] = r["subject_qid"] or None
            names[r["target_entity"]] = r["object_qid"] or None
        nodes = build_attributes(names)
        (out / f"kg_{s}.json").write_text(json.dumps(
            {"relation": fam, "n_nodes": len(nodes),
             "note": "type and geometry only; no administrative containment, no description",
             "nodes": nodes}, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{fam}: {len(rows)} rows from {len({r['pageid'] for r in rows})} articles")
    for s, rs in splits.items():
        c = collections.Counter(r["relation_label"] for r in rs)
        print(f"  {s:<5} {len(rs):>5}  " + "  ".join(f"{l}={c[l]}" for l in sorted(c)))


if __name__ == "__main__":
    main()
