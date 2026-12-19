"""OSM + Wikidata attribute store for one evaluation set (kg_mode "full").

    python3 02_text_to_triplets/scripts/build_full_kg.py --set trigger_disjoint

Reads the OSM geometry summaries (data/<family>/kg_*.json) and
data/wikipedia/raw/entities.jsonl; writes data/<family>/kg_<set>_full.json (test)
and kg_<set>_train_full.json (fine-tuning rows).

Added per place:
  osm_tags   a few descriptive OSM tags (place, admin_level, boundary, natural,
             waterway, highway, population, ...), only for a verified OSM match
  wikidata   instance of, country, continent, coordinates (when no OSM geometry),
             area, length, width, elevation, terrain, mountain range

Left out on purpose because they can state the relation under test: located in
the administrative entity (P131), part of (P361), shares border with (P47),
next to water (P206), the description ("city in the Western Cape") and aliases
(an alias can be the other place's name). At prompt time any remaining fact that
names the other place of the question is dropped as well (strategies/base.py).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

STEP = Path(__file__).resolve().parents[1]
RAW = STEP.parent / "data" / "wikipedia" / "raw"
OSM_TAGS = ("place", "admin_level", "boundary", "border_type", "natural", "waterway",
            "highway", "railway", "landuse", "water", "population", "ele")
UNITS = {"Q712226": "km2", "Q25343": "m2", "Q35852": "ha", "Q81292": "acre",
         "Q232291": "sq mi", "Q828224": "km", "Q11573": "m", "Q253276": "mi", "Q3710": "ft"}


def first_label(claims):
    if not claims:
        return None
    pref = [c for c in claims if c.get("rank") == "preferred"] or claims
    return pref[0].get("label")


def quantity(claims):
    for c in claims or []:
        u = UNITS.get(c.get("unit"))
        if u and c.get("amount") is not None:
            a = c["amount"]
            return f"{a:g} {u}" if isinstance(a, (int, float)) else f"{a} {u}"
    return None


def wikidata_facts(wd: dict, has_geom: bool) -> dict:
    out = {}
    types = [t for t in (wd.get("instance_of_labels") or []) if t][:6]
    if types:
        out["instance of"] = ", ".join(types)
    for key, name in (("P17_country", "country"), ("P30_continent", "continent"),
                      ("P706_located_on_terrain", "located on terrain feature"),
                      ("P4552_mountain_range", "mountain range")):
        v = first_label(wd.get(key))
        if v:
            out[name] = v
    if not has_geom and wd.get("P625_coordinates"):
        c = wd["P625_coordinates"][0]
        out["coordinates"] = f"{c['lat']:.2f}, {c['lon']:.2f}"
    for key, name in (("P2046_area", "area"), ("P2043_length", "length"),
                      ("P2049_width", "width"), ("P2044_elevation", "elevation")):
        v = quantity(wd.get(key))
        if v:
            out[name] = v
    return out


def build(d: Path, family: str, name: str, osm: dict) -> None:
    rows = list(csv.DictReader(open(d / f"{name}.csv", encoding="utf-8")))
    names = {}
    for r in rows:
        names[r["source_entity"]] = r["subject_qid"] or None
        names[r["target_entity"]] = r["object_qid"] or None
    wanted = {q for q in names.values() if q}
    ents = {}
    with open(RAW / "entities.jsonl", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("qid") in wanted:
                ents[e["qid"]] = e
    nodes, n_wd, n_tag = {}, 0, 0
    for nm, qid in sorted(names.items()):
        e = ents.get(qid) if qid else None
        node = dict(osm.get(nm) or {})
        if not node and not e:
            continue
        node.setdefault("name", nm)
        node.setdefault("kind", (e or {}).get("coarse_type") or "place")
        o = (e or {}).get("osm") or {}
        if o.get("status") == "verified":
            tags = {k: o["tags"][k] for k in OSM_TAGS if (o.get("tags") or {}).get(k)}
            if tags:
                node["osm_tags"] = tags
                n_tag += 1
        wd = wikidata_facts((e or {}).get("wikidata") or {}, node.get("lat") is not None)
        if wd:
            node["wikidata"] = wd
            n_wd += 1
        nodes[nm] = node
    (d / f"kg_{name}_full.json").write_text(json.dumps(
        {"relation": family, "n_nodes": len(nodes),
         "note": "OSM geometry summary + OSM tags + Wikidata; no P131/P361/P47/P206, "
                 "no description, no aliases",
         "nodes": nodes}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"kg_{name}_full: {len(nodes)}/{len(names)} places, {n_wd} with Wikidata facts, "
          f"{n_tag} with OSM tags")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="trigger_disjoint")
    ap.add_argument("--family", default="topological")
    a = ap.parse_args()
    d = STEP / "data" / a.family
    # OSM geometry summaries of every entity, from the main builder's stores
    osm = {}
    for s in ("train", "val", "eval", a.set):
        f = d / f"kg_{s}.json"
        if f.exists():
            osm.update(json.loads(f.read_text(encoding="utf-8"))["nodes"])
    for name in (a.set, f"{a.set}_train"):     # test store, and the fine-tuning store
        if (d / f"{name}.csv").exists():
            build(d, a.family, name, osm)


if __name__ == "__main__":
    main()
