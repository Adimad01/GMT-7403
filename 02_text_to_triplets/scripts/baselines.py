"""Non-LLM controls for step 2: the floor an LLM result has to clear.

    python3 02_text_to_triplets/scripts/baselines.py --family topological [--split eval]
    python3 02_text_to_triplets/scripts/baselines.py --family cardinal --split trigger_disjoint

1. majority     always the most frequent training label
2. bag_of_words multinomial naive Bayes on the sentence, place names masked
                (phase-1 control: what the wording gives away on its own)
3. trigger      the trigger phrase looked up in training (most frequent label);
                an UPPER bound on lexical matching, because the corpus labels were
                themselves assigned from the trigger by a regex lexicon. An LLM
                near this number is mostly reproducing the lexicon.
4. direction    cardinal only: the compass word of the trigger read as the label
                ("just south-east of" -> southeast_of), no training at all. On a
                trigger-disjoint split, where (3) falls back to the prior, this is
                the lexical ceiling that still applies, because the direction word
                cannot be held out (it IS the label).

--split trigger_disjoint scores data/<family>/trigger_disjoint.csv and learns from
trigger_disjoint_train.csv instead of train.csv.

Prints accuracy and macro-F1, and writes results/<family>/baselines_<split>.json.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path

STEP = Path(__file__).resolve().parents[1]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tokens(row: dict) -> list[str]:
    t = row["corpus"].lower()
    for col in ("source_entity", "target_entity"):
        v = (row.get(col) or "").strip().lower()
        if v:
            t = t.replace(v, " <place> ")
    return re.findall(r"[a-z]+", t)


def direction_label(trigger: str) -> str | None:
    """The compass direction a cardinal trigger names, as a label, or None."""
    t = re.sub(r"[\s-]+", "", trigger.lower())
    for d in ("northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west"):
        if d in t:
            return f"{d}_of"
    return None


def macro_f1(gold: list[str], pred: list[str]) -> float:
    labels = sorted(set(gold))
    f1s = []
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="topological")
    ap.add_argument("--split", default="eval", choices=["val", "eval", "trigger_disjoint"])
    args = ap.parse_args()
    data = STEP / "data" / args.family
    train_csv = "train.csv" if args.split in ("val", "eval") else f"{args.split}_train.csv"
    tr, ev = read(data / train_csv), read(data / f"{args.split}.csv")
    gold = [r["relation_label"] for r in ev]
    prior = collections.Counter(r["relation_label"] for r in tr)

    preds = {"majority": [prior.most_common(1)[0][0]] * len(ev)}

    counts = collections.defaultdict(collections.Counter)
    vocab = set()
    for r in tr:
        for w in tokens(r):
            counts[r["relation_label"]][w] += 1
            vocab.add(w)
    total = {l: sum(c.values()) for l, c in counts.items()}

    def nb(row):
        return max(prior, key=lambda l: math.log(prior[l] / len(tr)) + sum(
            math.log((counts[l][w] + 1) / (total[l] + len(vocab))) for w in tokens(row)))
    preds["bag_of_words"] = [nb(r) for r in ev]

    by_trigger = collections.defaultdict(collections.Counter)
    for r in tr:
        by_trigger[r["trigger"].lower()][r["relation_label"]] += 1
    preds["trigger"] = [(by_trigger.get(r["trigger"].lower()) or prior).most_common(1)[0][0]
                        for r in ev]

    if args.family == "cardinal":
        preds["direction"] = [direction_label(r["trigger"]) or prior.most_common(1)[0][0] for r in ev]

    out = {}
    print(f"{args.family} / {args.split}  n={len(ev)}")
    for name, p in preds.items():
        acc = sum(a == b for a, b in zip(gold, p)) / len(gold)
        f1 = macro_f1(gold, p)
        out[name] = {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "n": len(gold)}
        print(f"  {name:<13} accuracy {acc*100:5.1f} %   macro-F1 {f1*100:5.1f} %")
    res = STEP / "results" / args.family
    res.mkdir(parents=True, exist_ok=True)
    (res / f"baselines_{args.split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
