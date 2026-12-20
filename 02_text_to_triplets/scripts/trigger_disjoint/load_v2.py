"""Rows of one family from a corpus export, built exactly as
build_wikipedia_splits.load_rows does, plus review_flag.

    python3 load_v2.py <export dir with relations/paragraphs/entities.jsonl> <out dir> [family]"""
import csv, json, sys
from pathlib import Path
CORPUS = Path(sys.argv[1]); OUT = Path(sys.argv[2])
FAMILY = sys.argv[3] if len(sys.argv) > 3 else "topological"
NAMED = {"link", "self_name", "unlinked", "red_link"}
def jsonl(p):
    with p.open(encoding="utf-8") as f:
        for l in f:
            if l.strip(): yield json.loads(l)
paras = {p["paragraph_id"]: p for p in jsonl(CORPUS / "paragraphs.jsonl")}
labels = {e["qid"]: e["label"] for e in jsonl(CORPUS / "entities.jsonl") if e.get("qid")}
rows, seen = [], set()
for r in jsonl(CORPUS / "relations.jsonl"):
    if r["category"] != FAMILY or not r.get("object"): continue
    p = paras[r["paragraph_id"]]
    sentence = p["text"][r["sentence"]["start"]:r["sentence"]["end"]].strip()
    name = lambda a: labels.get(a.get("qid")) or a["surface"]
    subj, obj = name(r["subject"]), name(r["object"])
    if not sentence or subj == obj: continue
    key = (subj, r["predicate"], obj, sentence)
    if key in seen: continue
    seen.add(key)
    named = r["subject"]["kind"] in NAMED and r["object"]["kind"] in NAMED
    rf = r.get("review_flag") or ""
    if isinstance(rf, list): rf = ";".join(rf)
    rows.append({"source_entity": subj, "target_entity": obj, "corpus": sentence,
        "relation_label": r["predicate"], "ambiguity_level": "named" if named else "coreference",
        "relation_type": FAMILY, "subject_qid": r["subject"].get("qid") or "",
        "object_qid": r["object"].get("qid") or "", "trigger": r["trigger"]["text"],
        "pattern_id": r.get("pattern_id", ""), "relation_id": r["relation_id"],
        "paragraph_id": r["paragraph_id"], "pageid": str(p["pageid"]), "article_title": p["article_title"],
        "review_flag": rf})
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "corpus.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
print(len(rows), collections.Counter(r["relation_label"] for r in rows))
print(collections.Counter(r["review_flag"] for r in rows).most_common(12))
