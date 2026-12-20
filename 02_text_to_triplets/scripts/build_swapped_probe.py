"""Swapped-question probe for the cardinal trigger-disjoint test set.

    python3 02_text_to_triplets/scripts/build_swapped_probe.py [--family cardinal]

On cardinal rows the silver label is always the compass word of the trigger
("south-east of" -> southeast_of): reading that word alone scores 100 % on
trigger_disjoint (scripts/baselines.py, "direction"). The probe asks the same
question the other way round: subject and object are swapped and the gold label
is the opposite direction (southeast_of -> northwest_of). Copying the compass word
now scores 0 %; only a model that works out which place is the reference can
answer. Same sentences, same 318 rows, same demonstrations (unswapped train rows).

Writes into data/<family>/:
    trigger_disjoint_swapped.csv, _manifest.json, _fewshot_manifest.json,
    kg_trigger_disjoint_swapped.json, kg_trigger_disjoint_swapped_full.json
Run with SPATIAL_EVAL_SET=trigger_disjoint_swapped (results_trigger_disjoint_swapped_v2/).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from build_wikipedia_splits import manifest

STEP = Path(__file__).resolve().parents[1]
SRC, NAME = "trigger_disjoint", "trigger_disjoint_swapped"
OPPOSITE = {"north_of": "south_of", "south_of": "north_of", "east_of": "west_of",
            "west_of": "east_of", "northeast_of": "southwest_of", "southwest_of": "northeast_of",
            "northwest_of": "southeast_of", "southeast_of": "northwest_of"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="cardinal")
    a = ap.parse_args()
    d = STEP / "data" / a.family
    rows = list(csv.DictReader(open(d / f"{SRC}.csv", encoding="utf-8")))
    out = []
    for r in rows:
        s = dict(r)
        s["source_entity"], s["target_entity"] = r["target_entity"], r["source_entity"]
        s["subject_qid"], s["object_qid"] = r["object_qid"], r["subject_qid"]
        s["relation_label"] = OPPOSITE[r["relation_label"]]
        s["original_label"] = r["relation_label"]
        out.append(s)
    with open(d / f"{NAME}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    man = manifest(a.family, NAME, out)
    man["split_rule"] = (f"the {SRC} test rows with subject and object swapped and the "
                         "label replaced by its opposite direction")
    (d / f"{NAME}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")

    fs = json.loads((d / f"{SRC}_fewshot_manifest.json").read_text(encoding="utf-8"))
    fs["eval_manifest_sha256"] = man["manifest_sha256"]
    fs["note"] = f"same demonstrations as {SRC} (unswapped train rows)"
    (d / f"{NAME}_fewshot_manifest.json").write_text(json.dumps(fs, indent=1), encoding="utf-8")
    for suffix in ("", "_full"):
        if (d / f"kg_{SRC}{suffix}.json").exists():
            shutil.copyfile(d / f"kg_{SRC}{suffix}.json", d / f"kg_{NAME}{suffix}.json")
    print(f"{NAME}: {len(out)} rows")


if __name__ == "__main__":
    main()
