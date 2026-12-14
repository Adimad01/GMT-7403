"""Draw a reproducible manual-audit sample (seed 2026): N accepted relations per category
from data/final/relations.jsonl, written to reports/manual_audit_sample.csv with the sentence.
Verdicts (correct / partial / wrong + note) are recorded in reports/manual_audit.jsonl and
summarised by 08_report.py. --summarize writes reports/manual_audit.md and .csv."""
import argparse
import random
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
from spatialcorpus.common import CATEGORIES, FINAL, REPORTS, read_jsonl, write_csv

ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=15)
ap.add_argument("--seed", type=int, default=2027)
ap.add_argument("--summarize", action="store_true")
args = ap.parse_args()
pars = {p["paragraph_id"]: p for p in read_jsonl(FINAL / "paragraphs.jsonl")}
rels = list(read_jsonl(FINAL / "relations.jsonl"))
if not args.summarize:
    rnd = random.Random(args.seed)
    rows = []
    for c in CATEGORIES:
        rc = sorted([r for r in rels if r["category"] == c], key=lambda r: r["relation_id"])
        for r in rnd.sample(rc, min(args.n, len(rc))):
            t = pars[r["paragraph_id"]]["text"]
            rows.append({"relation_id": r["relation_id"], "category": c, "predicate": r["predicate"],
                         "triple": " | ".join(x or "" for x in r["triple"]), "subject_source": r["subject_source"],
                         "sentence": t[r["sentence"]["start"]:r["sentence"]["end"]]})
    write_csv(REPORTS / "manual_audit_sample.csv", rows)
    print(len(rows), "rows")
else:
    audit = list(read_jsonl(REPORTS / "manual_audit.jsonl"))
    rmap = {r["relation_id"]: r for r in rels}
    for a in audit:
        r = rmap.get(a["relation_id"])
        now = " | ".join(x or "" for x in r["triple"]) if r else None
        a["in_final_dataset"] = "same" if now == a["triple"] else ("changed: " + now if now else "removed")
    write_csv(REPORTS / "manual_audit.csv", audit)
    byc = defaultdict(Counter)
    errs = Counter()
    for a in audit:
        byc[a["category"]][a["verdict"]] += 1
        if a["verdict"] != "correct" and a.get("error_type"):
            errs[a["error_type"]] += 1
    L = ["# Manual audit of accepted relations", "",
         f"Sample: {len(audit)} accepted relations (up to {args.n} per category, random seed {args.seed}, `scripts/09_audit_sample.py --seed {args.seed}`).",
         "Judged by the assistant that built the pipeline (Claude), reading the sentence: **not** an independent human annotation;",
         "it estimates precision of the silver annotation and lists error types. Verdicts: correct = triple, predicate and",
         "category are right; partial = right category/trigger but an argument is imprecise (e.g. a part of the entity, a",
         "neighbouring entity of a list); wrong = wrong argument or not a spatial relation.", "",
         "| category | n | correct | partial | wrong | precision (strict) | precision (lenient: correct+partial) |", "|---|---|---|---|---|---|---|"]
    tot = Counter()
    for c in CATEGORIES:
        v = byc[c]
        n = sum(v.values())
        tot.update(v)
        if n:
            L.append(f"| {c} | {n} | {v['correct']} | {v['partial']} | {v['wrong']} | {100*v['correct']/n:.0f}% | {100*(v['correct']+v['partial'])/n:.0f}% |")
    n = sum(tot.values())
    if n:
        L.append(f"| **all** | {n} | {tot['correct']} | {tot['partial']} | {tot['wrong']} | {100*tot['correct']/n:.0f}% | {100*(tot['correct']+tot['partial'])/n:.0f}% |")
    ch = Counter(a["in_final_dataset"].split(":")[0] for a in audit)
    L += ["", f"After the audit, two last fixes were applied (Wikidata classes are not places; a trigger inside a parenthesis needs a head mention). Status of the audited relations in the final dataset: {dict(ch)}. Removed or changed items are listed below.", ""]
    r1 = list(read_jsonl(REPORTS / "manual_audit_round1.jsonl"))
    if r1:
        b1 = defaultdict(Counter)
        for a in r1:
            b1[a["category"]][a["verdict"]] += 1
        L += ["## Round 1 (before the audit-driven fixes, seed 2026)", "",
              "| category | n | correct | partial | wrong |", "|---|---|---|---|---|"]
        t1 = Counter()
        for c in CATEGORIES:
            v = b1[c]; t1.update(v)
            L.append(f"| {c} | {sum(v.values())} | {v['correct']} | {v['partial']} | {v['wrong']} |")
        L.append(f"| **all** | {sum(t1.values())} | {t1['correct']} | {t1['partial']} | {t1['wrong']} |")
        L += ["", "Round-1 errors led to the fixes listed in `reports/pilot_iterations.md` (section 'Audit-driven fixes').", ""]
    L += ["", "## Error types (round 2, partial + wrong)", ""] + [f"- {k}: {v}" for k, v in errs.most_common()]
    L += ["", "## Non-correct items", ""]
    for a in audit:
        if a["verdict"] != "correct":
            L.append(f"- `{a['relation_id']}` ({a['category']}, {a['verdict']}, {a.get('error_type')}): {a['triple']} — {a.get('note','')} [final dataset: {a['in_final_dataset']}]")
    (REPORTS / "manual_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("summary written")
