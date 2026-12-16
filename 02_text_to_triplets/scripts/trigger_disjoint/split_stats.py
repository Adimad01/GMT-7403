"""Per-split vocabulary and overlap statistics for the topological splits
(GMT-7403, branch hub-pipeline, 02_text_to_triplets/data/topological)."""
import collections, csv, json, re, sys
from pathlib import Path

DATA = Path(sys.argv[1]); OUT = Path(sys.argv[2])
SPLITS = [(a.split("=")[0], a.split("=")[1]) for a in sys.argv[3:]] or [("train", "train.csv"), ("val", "val.csv"), ("test", "eval.csv")]
INPUT = ", ".join(f for _, f in SPLITS) + " (" + DATA.name + ")"
TOK = re.compile(r"[^\W\d_]+(?:['\-][^\W\d_]+)*")   # letter words, accents kept
CODE = Path(__file__).read_text()
rows = {s: list(csv.DictReader(open(DATA / f, encoding="utf-8"))) for s, f in SPLITS}
names = [s for s, _ in SPLITS]

def words(text): return TOK.findall(text.lower())
# one sentence can yield several rows (one per relation): count each distinct sentence once
sents = {s: list(dict.fromkeys(r["corpus"] for r in rows[s])) for s in names}
cnt = {s: collections.Counter(w for t in sents[s] for w in words(t)) for s in names}
# words that occur inside any entity name, in any split (place names, mostly)
namew = {w for s in names for r in rows[s] for e in (r["source_entity"], r["target_entity"]) for w in words(e)}
voc = {s: set(cnt[s]) for s in names}
ents = {s: {e for r in rows[s] for e in (r["source_entity"], r["target_entity"])} for s in names}
trig = {s: {r["trigger"].lower().strip() for r in rows[s]} for s in names}
meta = lambda inp: [{"label": "split_stats.py", "value": CODE, "type": "code", "lang": "python"},
                    {"label": "Input", "value": inp}]
def dump(name, data, inp=None):
    inp = inp or INPUT
    (OUT / f"{name}.json").write_text(json.dumps({"rows": data, "meta": meta(inp)}, ensure_ascii=False))

# summary
summary = []
for s in names:
    others = set().union(*(voc[o] for o in names if o != s))
    uniq = voc[s] - others
    summary.append({"split": s, "rows": len(rows[s]),
        "articles": len({r["pageid"] for r in rows[s]}), "sentences": len(sents[s]),
        "tokens": sum(cnt[s].values()), "vocab": len(voc[s]),
        "unique_words": len(uniq), "unique_non_name": len(uniq - namew), "unique_pct": round(100 * len(uniq) / len(voc[s]), 1),
        "unseen_in_train_pct": None if s == "train" else round(100 * len(voc[s] - voc["train"]) / len(voc[s]), 1),
        "distinct_entities": len(ents[s]), "distinct_triggers": len(trig[s])})
dump("split_summary", summary)

# labels
labels = sorted({r["relation_label"] for s in names for r in rows[s]},
                key=lambda l: -sum(r["relation_label"] == l for r in rows["train"]))
lab = []
for s in names:
    c = collections.Counter(r["relation_label"] for r in rows[s])
    for l in labels:
        lab.append({"split": s, "label": l, "count": c[l], "pct": round(100 * c[l] / len(rows[s]), 1)})
dump("labels", lab)

# venn
T, E = voc["train"], voc["test"]
V = voc.get("val", set())
venn = [{"region": k, "words": len(v)} for k, v in ([
    ("train only", T - V - E), ("val only", V - T - E), ("test only", E - T - V),
    ("train + val", (T & V) - E), ("train + test", (T & E) - V), ("val + test", (V & E) - T),
    ("all three", T & V & E)] if V else [("train only", T - E), ("test only", E - T), ("shared", T & E)])]
dump("venn", venn)

# top unique words
top = []
for s in names:
    others = set().union(*(voc[o] for o in names if o != s))
    for kind, keep in (("all", lambda w: True), ("non-name", lambda w: w not in namew)):
        u = sorted(((w, n) for w, n in cnt[s].items() if w not in others and keep(w)), key=lambda x: (-x[1], x[0]))[:20]
        for i, (w, n) in enumerate(u, 1):
            top.append({"split": s, "kind": kind, "rank": i, "word": w, "count": n})
dump("top_unique", top)

# trigger overlap per label (val/test rows whose exact trigger occurs in train)
tro = []
for s in [n for n in names if n != "train"]:
    for l in labels:
        rs = [r for r in rows[s] if r["relation_label"] == l]
        if not rs: continue
        hit = sum(r["trigger"].lower().strip() in trig["train"] for r in rs)
        tro.append({"split": s, "label": l, "rows": len(rs), "trigger_in_train": hit,
                    "pct": round(100 * hit / len(rs), 1)})
    rs = rows[s]; hit = sum(r["trigger"].lower().strip() in trig["train"] for r in rs)
    tro.append({"split": s, "label": "all", "rows": len(rs), "trigger_in_train": hit, "pct": round(100 * hit / len(rs), 1)})
dump("trigger_overlap", tro)

# top triggers in test with train counts
trc = {s: collections.Counter(r["trigger"].lower().strip() for r in rows[s]) for s in names}
tt = [{"trigger": t, "test": n, **({"val": trc["val"][t]} if "val" in trc else {}), "train": trc["train"][t]} for t, n in trc["test"].most_common(15)]
dump("top_triggers", tt)

# entity overlap
eo = []
for s in [n for n in names if n != "train"]:
    rs = rows[s]
    src = sum(r["source_entity"] in ents["train"] for r in rs)
    tgt = sum(r["target_entity"] in ents["train"] for r in rs)
    both = sum(r["source_entity"] in ents["train"] and r["target_entity"] in ents["train"] for r in rs)
    pair = {(r["source_entity"], r["target_entity"]) for r in rows["train"]}
    pr = sum((r["source_entity"], r["target_entity"]) in pair for r in rs)
    eo.append({"split": s, "rows": len(rs), "distinct_entities": len(ents[s]),
               "entities_in_train": len(ents[s] & ents["train"]),
               "entities_in_train_pct": round(100 * len(ents[s] & ents["train"]) / len(ents[s]), 1),
               "rows_source_in_train_pct": round(100 * src / len(rs), 1),
               "rows_target_in_train_pct": round(100 * tgt / len(rs), 1),
               "rows_both_in_train_pct": round(100 * both / len(rs), 1),
               "rows_same_pair_in_train_pct": round(100 * pr / len(rs), 1)})
dump("entity_overlap", eo)
for f in sorted(OUT.glob("*.json")):
    print(f.name, json.dumps(json.loads(f.read_text())["rows"])[:900])
