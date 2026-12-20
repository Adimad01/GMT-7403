"""Train/test split of one relation family (topological by default, or cardinal) in which no spatial-relation
indicator word of a trigger occurs on both sides (validation dropped; the old
train/val/eval rows are pooled first).

Indicator words of a trigger: its words minus function words and adverbs, crudely
stemmed (borders/bordered/bordering -> border); for the 'a <noun> in' pattern only
the preposition counts. Each indicator word is assigned to train or test. A row goes
to the side that owns all its words; a row whose words fall on both sides is marked held_out.
Train-side rows from a Wikipedia article that has any test row are marked held_out, so no
sentence or article appears in both splits.

    python3 build_disjoint.py <corpus.csv | dir with train/val/eval.csv> <out dir> [family]

Cardinal: the direction word is the label, so the held-out words are the FRAME words
around it (stems.cardinal_indicators). Test = the "in ..." frames (in the north, in
northern X, in the north of X) and "at the X of"; train = bare "X of", "to the X (of)",
"on the X (side of)", "X part/end/coast/... of", "bordered/bounded to the X by"."""
import collections, csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from stems import indicators, cardinal_indicators

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
FAMILY = sys.argv[3] if len(sys.argv) > 3 else "topological"
# words held out for test: the smaller lexical family of each label that has two
TEST_WORDS = {"encompass", "enclos", "span", "coextensive", "coincid", "extend", "into", "beyond",
              "bound", "within", "inside", "sits"}
if FAMILY == "cardinal":
    TEST_WORDS = {"in", "at"}
    indicators = cardinal_indicators
# SRC is either a folder with the old train/val/eval CSVs or a corpus.csv (with review_flag)
if SRC.is_file():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
else:
    rows = [r for f in ("train.csv", "val.csv", "eval.csv") for r in csv.DictReader(open(SRC / f, encoding="utf-8"))]
def flagged(r):   # review flags other than a QLever place-type difference set the row aside
    return any(f and f != "qlever_type_diff" for f in r.get("review_flag", "").split(";"))
side = {}
for r in rows:
    ws = indicators(r["trigger"], r["pattern_id"])
    r["indicator_words"] = " ".join(sorted(ws))
    t = ws & TEST_WORDS
    side[r["relation_id"]] = "test" if t == ws else ("train" if not t else "held_out_mixed_words")
for r in rows:
    if flagged(r): side[r["relation_id"]] = "held_out_review_flag"
test_articles = {r["pageid"] for r in rows if side[r["relation_id"]] == "test"}
for r in rows:
    if side[r["relation_id"]] == "train" and r["pageid"] in test_articles:
        side[r["relation_id"]] = "held_out_same_article"
cols = list(rows[0].keys())
for s in ("train", "test"):
    with open(OUT / f"{s}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        w.writerows(r for r in rows if side[r["relation_id"]] == s)
# nothing is deleted: every row is in all_rows.csv with its split; held_out rows also in held_out.csv
with open(OUT / "held_out.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols + ["held_out_reason"]); w.writeheader()
    for r in rows:
        if side[r["relation_id"]].startswith("held_out"): w.writerow({**r, "held_out_reason": side[r["relation_id"]][9:]})
with open(OUT / "all_rows.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols + ["split", "held_out_reason"]); w.writeheader()
    for r in rows:
        sd = side[r["relation_id"]]
        w.writerow({**r, "split": "held_out" if sd.startswith("held_out") else sd, "held_out_reason": sd[9:] if sd.startswith("held_out") else ""})
c = collections.Counter(side.values()); print(c)
lab = collections.Counter((side[r["relation_id"]], r["relation_label"]) for r in rows)
for l in sorted({r["relation_label"] for r in rows}):
    print(f"{l:12s} train {lab['train',l]:4d} test {lab['test',l]:4d} mixed {lab['held_out_mixed_words',l]:3d} article {lab['held_out_same_article',l]:3d} flag {lab['held_out_review_flag',l]:3d}")
trw = {w for r in rows if side[r["relation_id"]] == "train" for w in r["indicator_words"].split()}
tew = {w for r in rows if side[r["relation_id"]] == "test" for w in r["indicator_words"].split()}
print("shared indicator words:", trw & tew)
