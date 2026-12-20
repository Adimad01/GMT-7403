"""Register the trigger-disjoint split as an evaluation set.

    python3 02_text_to_triplets/scripts/build_trigger_disjoint_eval.py --src <dir>

<dir> holds train.csv and test.csv from scripts/trigger_disjoint/build_disjoint.py
(train and test share no spatial-relation indicator word; validation dropped).
Writes into data/topological/:

    trigger_disjoint.csv                   the test rows (scored)
    trigger_disjoint_train.csv             the train rows (few-shot demo pool)
    trigger_disjoint_manifest.json         frozen test rows with sha256
    trigger_disjoint_fewshot_manifest.json test row -> 3 demos from the train rows
    kg_trigger_disjoint.json               OSM attributes of the test entities

Run against it with SPATIAL_EVAL_SET=trigger_disjoint; results go under
results_trigger_disjoint/, apart from the main grid.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from build_wikipedia_splits import fewshot, manifest

STEP = Path(__file__).resolve().parents[1]
NAME = "trigger_disjoint"


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--family", default="topological")
    ap.add_argument("--exclude-labels", nargs="*", default=["part_of"],
                    help="labels never used as demonstrations (not in the allowed set)")
    a = ap.parse_args()
    out = STEP / "data" / a.family
    shutil.copyfile(a.src / "test.csv", out / f"{NAME}.csv")
    shutil.copyfile(a.src / "train.csv", out / f"{NAME}_train.csv")
    test, train = read(out / f"{NAME}.csv"), read(out / f"{NAME}_train.csv")

    man = manifest(a.family, NAME, test)
    man["split_rule"] = ("train and test share no spatial-relation indicator word "
                         "(scripts/trigger_disjoint/build_disjoint.py)")
    (out / f"{NAME}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")

    fs = fewshot(a.family, test, train, man["manifest_sha256"], exclude=set(a.exclude_labels))
    fs["excluded_demo_labels"] = sorted(a.exclude_labels)
    fs.update(demo_csv=f"data/{a.family}/{NAME}_train.csv", demo_split=f"{NAME}_train",
              selection_rule=fs["selection_rule"].replace("validation rows", "trigger-disjoint train rows"))
    (out / f"{NAME}_fewshot_manifest.json").write_text(json.dumps(fs, indent=1), encoding="utf-8")

    # Attributes: the old train/val/eval stores already hold every entity of the pooled rows.
    pool = {}
    for s in ("train", "val", "eval"):
        pool.update(json.loads((out / f"kg_{s}.json").read_text(encoding="utf-8"))["nodes"])
    names = {r[c] for r in test for c in ("source_entity", "target_entity")}
    nodes = {n: pool[n] for n in sorted(names) if n in pool}
    (out / f"kg_{NAME}.json").write_text(json.dumps(
        {"relation": a.family, "n_nodes": len(nodes),
         "note": "type and geometry only; no administrative containment, no description",
         "nodes": nodes}, indent=1, ensure_ascii=False), encoding="utf-8")
    geo = sum(1 for v in nodes.values() if v.get("lat") is not None)
    print(f"{NAME}: test {len(test)} rows, demo pool {len(train)} rows, "
          f"{len(nodes)}/{len(names)} test entities in the store, {geo} with OSM geometry")


if __name__ == "__main__":
    main()
