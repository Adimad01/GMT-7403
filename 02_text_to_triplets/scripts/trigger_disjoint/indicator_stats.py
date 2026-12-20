"""Indicator words of the trigger-disjoint split: rows per word, label and side, and how
often a train indicator word still appears elsewhere in a test sentence."""
import collections, csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from stems import stem, FUNC
D = Path(sys.argv[1]); OUT = Path(sys.argv[2])
code = (Path(__file__).read_text() + "\n# ---- stems.py ----\n" + (Path(__file__).parent / "stems.py").read_text())
meta = [{"label": "indicator_stats.py + stems.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "train.csv, test.csv, held_out.csv (trigger-disjoint split)"}]
sides = {s: list(csv.DictReader(open(D / f"{s}.csv", encoding="utf-8"))) for s in ("train", "test", "held_out")}
agg = collections.defaultdict(lambda: {"train": 0, "test": 0, "held_out": 0, "labels": set(), "examples": collections.Counter()})
for s, rs in sides.items():
    for r in rs:
        for w in r["indicator_words"].split():
            a = agg[w]; a[s] += 1; a["labels"].add(r["relation_label"]); a["examples"][r["trigger"].lower()] += 1
rows = [{"word": w, "side": "test" if a["test"] else ("train" if a["train"] else "held out only"),
         "labels": ", ".join(sorted(a["labels"])), "train": a["train"], "test": a["test"], "held_out": a["held_out"],
         "example_triggers": ", ".join(t for t, _ in a["examples"].most_common(3))}
        for w, a in sorted(agg.items(), key=lambda x: (-(x[1]["train"] + x[1]["test"]), x[0]))]
(OUT / "indicator_words.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False))
train_words = {w for r in sides["train"] for w in r["indicator_words"].split()}
toks = lambda t: {stem(w) for w in re.findall(r"[^\W\d_]+", t.lower()) if w not in FUNC}
hit = collections.Counter()
for r in sides["test"]:
    for w in toks(r["corpus"]) & train_words: hit[w] += 1
anyhit = sum(bool(toks(r["corpus"]) & train_words) for r in sides["test"])
anyhit_noin = sum(bool(toks(r["corpus"]) & (train_words - {"in", "on"})) for r in sides["test"])
leak = [{"measure": "Test rows whose sentence contains any train indicator word", "rows": anyhit, "pct": round(100 * anyhit / len(sides["test"]), 1)},
        {"measure": "Same, ignoring the prepositions 'in' and 'on'", "rows": anyhit_noin, "pct": round(100 * anyhit_noin / len(sides["test"]), 1)}]
leak += [{"measure": f"Sentence contains '{w}'", "rows": n, "pct": round(100 * n / len(sides["test"]), 1)} for w, n in hit.most_common(8)]
(OUT / "sentence_leak.json").write_text(json.dumps({"rows": leak, "meta": meta}, ensure_ascii=False))
print(json.dumps(leak, indent=0)[:1500]); print([ (r["word"],r["side"],r["train"],r["test"]) for r in rows][:30])
