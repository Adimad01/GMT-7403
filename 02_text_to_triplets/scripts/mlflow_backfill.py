"""Load the evaluation cells already on disk into MLflow.

Walks results/ and every results_*/ directory, and for each cell (a folder with
run.json and predictions.jsonl) creates one finished MLflow run carrying the
same parameters, metrics and artifacts a new run logs (triplet_eval.tracking).
A cell already loaded, or already tracked by a live run (mlflow_run_id in the
folder), is skipped, so the script can be run again after every grid.

    cd 02_text_to_triplets
    PYTHONPATH=src python3 scripts/mlflow_backfill.py            # everything
    PYTHONPATH=src python3 scripts/mlflow_backfill.py --dry-run  # list only
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from triplet_eval import tracking
from triplet_eval.config import LABELS, REPO_ROOT
from triplet_eval.metrics import load_predictions


def cells(root: Path):
    for d in sorted([root / "results", *root.glob("results_*")]):
        if d.is_dir():
            for run_json in sorted(d.rglob("run.json")):
                if (run_json.parent / "predictions.jsonl").exists():
                    yield d, run_json.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not tracking.enabled():
        print("mlflow is not installed (pip install --user 'mlflow>=3.4,<4') "
              "or SPATIAL_MLFLOW=0")
        return 1
    mlflow = tracking._mlflow()
    client = mlflow.MlflowClient()
    n_new = n_skip = 0
    for res_dir, cell in cells(REPO_ROOT):
        src = str(cell.relative_to(REPO_ROOT))
        summary = json.loads((cell / "run.json").read_text(encoding="utf-8"))
        relation = summary["relation"]
        eval_set = "eval" if res_dir.name == "results" else res_dir.name[len("results_"):]
        exp_name = f"step2/{relation}/{eval_set}"
        if (cell / tracking.RUN_ID_FILE).exists():
            n_skip += 1
            continue
        exp_id = tracking._experiment(exp_name) if not args.dry_run else None
        if exp_id and client.search_runs(
                [exp_id], f"tags.`backfill.source` = '{src}'", max_results=1):
            n_skip += 1
            continue
        print(f"  {exp_name:40s} {summary['run_id']}")
        n_new += 1
        if args.dry_run:
            continue

        records = load_predictions(cell / "predictions.jsonl")
        labels = summary.get("labels") or LABELS.get(relation, [])
        final = {r["row_index"]: r for r in records}
        model = summary.get("model") or {}
        params = {
            "relation": relation, "strategy": summary["strategy"],
            "seed": summary["seed"], "eval_set": eval_set,
            "results_dir": res_dir.name,
            "prompt_version": summary.get("prompt_version", "v1"),
            "strategy_description": summary.get("strategy_description"),
            "eval_manifest_sha256": summary.get("eval_manifest_sha256"),
            "fewshot_manifest_sha256": summary.get("fewshot_manifest_sha256"),
            "n_examples": summary.get("n_examples"),
            "model": model,
        }
        when = summary.get("finished_at")
        ts = int(datetime.fromisoformat(when).timestamp() * 1000) if when else None
        run = client.create_run(
            exp_id, start_time=ts, run_name=summary["run_id"],
            tags={"step": "02_text_to_triplets", "kind": "evaluation",
                  "backfill.source": src, **tracking.adapter_tags(model.get("adapter"))})
        rid = run.info.run_id
        flat = {tracking._safe_key(k): ("" if v is None else str(v)[:6000])
                for k, v in tracking._flat(params).items()}
        metrics = {**tracking.eval_metrics(final, labels),
                   "n_completed": summary.get("n_completed"),
                   "n_failed": summary.get("n_failed")}
        from mlflow.entities import Metric, Param
        client.log_batch(
            rid,
            metrics=[Metric(tracking._safe_key(k), float(v), ts or 0, 0)
                     for k, v in metrics.items() if isinstance(v, (int, float))],
            params=[Param(k, v) for k, v in flat.items()])
        client.log_artifact(rid, str(cell / "run.json"))
        client.log_artifact(rid, str(cell / "predictions.jsonl"))
        client.set_terminated(rid, "FINISHED", end_time=ts)
    print(f"\n  {n_new} cell(s) {'to load' if args.dry_run else 'loaded'}, "
          f"{n_skip} already in MLflow  ({tracking.tracking_uri()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
