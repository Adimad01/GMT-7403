"""Run one (relation, strategy, seed) cell and write structured results.

Output layout, one directory per cell:

    results/<relation>/<strategy>/seed<N>/
        predictions.jsonl   one JSON object per evaluation row
        run.json            config, manifest hashes, counts, timing
        traces.jsonl        every prompt and completion  (--save-traces)

Resume semantics: a row already recorded with ``status="ok"`` is never
recomputed. Rows recorded with ``status="error"`` are retried. That is what
makes "rerun the failures without repeating the successes" a single command.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path

from . import tracking
from .config import LOGS_DIR, PROMPT_VERSION, RunConfig
from .data import load_kg, load_demos, load_examples, labels_for
from .model import Backend, build_backend
from .strategies import Context, get_strategy

log = logging.getLogger(__name__)


def setup_logging(verbose: bool = False, log_file: Path | None = None) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def _load_done(path: Path) -> dict[int, dict]:
    """Existing predictions, keyed by row index. Malformed lines are dropped."""
    done: dict[int, dict] = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[rec["row_index"]] = rec
            except (json.JSONDecodeError, KeyError):
                # A truncated final line is expected if a run was killed
                # mid-write. Skip it; the row will simply be recomputed.
                continue
    return done


LEDGER = Path(__file__).resolve().parents[2] / "experiments" / "ledger.jsonl"


def _git_commit() -> str | None:
    """The revision the code was at, so a result can be traced to its source."""
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=LEDGER.parents[1], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _record(summary: dict, final: dict) -> None:
    """Append one line to the permanent experiment ledger.

    results/ and logs/ are both ignored by git and have been deleted outright
    several times in the course of this work, taking every trace of what had
    been run with them. The ledger lives outside both, is committed, and is only
    ever appended to, so the history of what ran -- against which data, at which
    revision, with what outcome -- survives anything done to the results.
    """
    if summary.get("model", {}).get("backend") == "mock":
        return                       # dry runs and tests are not experiments
    try:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        ok = [r for r in final.values() if r.get("status") == "ok"]
        by_level: dict[str, list[int]] = {}
        for r in ok:
            by_level.setdefault(r.get("ambiguity_level", "?"), []).append(
                bool(r.get("correct")))
        rec = {
            "finished_at": summary["finished_at"],
            "git_commit": _git_commit(),
            "run_id": summary["run_id"],
            "relation": summary["relation"],
            "strategy": summary["strategy"],
            "seed": summary["seed"],
            "model_id": (summary.get("model") or {}).get("model_id"),
            "backend": (summary.get("model") or {}).get("backend"),
            "eval_manifest_sha256": summary["eval_manifest_sha256"],
            "fewshot_manifest_sha256": summary["fewshot_manifest_sha256"],
            "n_examples": summary["n_examples"],
            "n_completed": summary["n_completed"],
            "n_failed": summary["n_failed"],
            "n_unparsed": summary["n_unparsed"],
            "accuracy": (round(sum(r.get("correct", False) for r in ok) / len(ok), 4)
                         if ok else None),
            "accuracy_by_level": {k: round(sum(v) / len(v), 4)
                                  for k, v in sorted(by_level.items())},
            "elapsed_seconds": summary["elapsed_seconds"],
        }
        with LEDGER.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception as exc:                              # noqa: BLE001
        # Losing the ledger entry must never lose the run it describes.
        log.warning("could not append to the experiment ledger: %s", exc)


def run_cell(cfg: RunConfig, backend: Backend | None = None,
             save_traces: bool = False) -> dict:
    """Execute one cell. Returns its summary dict."""
    out_dir = cfg.result_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    trace_path = out_dir / "traces.jsonl"

    examples, eval_hash = load_examples(cfg.relation, limit=cfg.limit,
                                        row_indices=cfg.rows)

    # A subset run writes the same predictions file as a full one. Letting it
    # land on a finished cell would replace a complete result with a handful
    # of rows -- and this project has already lost a run that way once, to a
    # three-row smoke test. Send subsets to their own seed.
    if (cfg.rows or cfg.limit) and (out_dir / "run.json").exists():
        try:
            prior_n = json.loads((out_dir / "run.json").read_text(
                encoding="utf-8")).get("n_completed", 0)
        except Exception:
            prior_n = 0
        if prior_n > len(examples):
            raise RuntimeError(
                f"{cfg.run_id}: {out_dir} already holds a run of {prior_n} rows; "
                f"this one would write {len(examples)} over it. Use a different "
                f"seed for a subset, e.g. --seeds 99.")
    labels = labels_for(cfg.relation)

    strategy_cls = get_strategy(cfg.strategy)
    strategy = strategy_cls()

    demos = demo_hash = None
    # Keyed on the strategy's own declared pool rather than its name, so a
    # third demo source would not need another branch here.
    demo_source = getattr(strategy, "demo_source", None)
    if demo_source:
        demos, demo_hash = load_demos(cfg.relation, demo_source)

    # Resume matches rows by index, which is only meaningful while the data
    # behind those indices is unchanged. After the corpus is regenerated the
    # same index refers to a different item, so predictions kept from before
    # would be scored against text they never saw. run.json records the
    # manifest hash the results were produced under; a mismatch means they
    # describe a corpus that no longer exists.
    prior = out_dir / "run.json"
    if cfg.resume and prior.exists():
        try:
            was = json.loads(prior.read_text(encoding="utf-8"))
            old = was.get("eval_manifest_sha256")
        except Exception:
            old = None
        old_demo = was.get("fewshot_manifest_sha256") if 'was' in dir() else None
        if (demo_source and old_demo and demo_hash
                and old_demo != demo_hash):
            raise RuntimeError(
                f"{cfg.run_id}: results in {out_dir} used few-shot "
                f"demonstrations {old_demo[:12]}, but the demo map now hashes "
                f"to {demo_hash[:12]}. The prompts have changed, so resuming "
                f"would mix answers given under different demonstrations. "
                f"Delete this directory and run the cell again.")
        if old and old != eval_hash:
            raise RuntimeError(
                f"{cfg.run_id}: results in {out_dir} were produced against eval "
                f"manifest {old[:12]}, but the data now hashes to "
                f"{eval_hash[:12]}. Row indices no longer refer to the same "
                f"items, so resuming would mix answers to different questions. "
                f"Delete this directory (or all of results/) and start the cell "
                f"again.")

    done = _load_done(pred_path) if cfg.resume else {}
    todo = [e for e in examples
            if done.get(e.row_index, {}).get("status") != "ok"]
    n_retry = sum(1 for e in examples
                  if done.get(e.row_index, {}).get("status") == "error")

    log.info("%s | %d rows total, %d already done, %d to run (%d retries)",
             cfg.run_id, len(examples), len(examples) - len(todo), len(todo), n_retry)

    if backend is None:
        backend = build_backend(cfg.model)

    # The facts are loaded once per cell, not per row: the store is small and
    # the same for every question in the cell.
    kg = (load_kg(cfg.relation, full=cfg.model.kg_mode == "full")
          if cfg.model.kg_mode in ("input", "full") else None)
    if kg is not None and cfg.model.kg_mode == "full":
        kg = {**kg, "__full__": True}
    if kg:
        log.info("%s | knowledge store: %d entities", cfg.run_id, len(kg))
    ctx = Context(relation=cfg.relation, labels=labels, seed=cfg.seed,
                  generate=backend.generate, demos=demos, kg=kg)

    # MLflow: one run per cell, reopened by the next session if the server
    # stops mid-cell. Dry runs and tests are not experiments, as for the ledger.
    track = cfg.model.backend != "mock" or os.environ.get("SPATIAL_MLFLOW_MOCK") == "1"
    with (tracking.start(tracking.eval_experiment(cfg.relation), cfg.run_id,
                         id_file=out_dir / tracking.RUN_ID_FILE,
                         tags={"step": "02_text_to_triplets", "kind": "evaluation",
                               "git_commit": _git_commit() or "",
                               **tracking.adapter_tags(cfg.model.adapter)})
          if track else nullcontext(tracking.Run(None))) as mlrun:
        mlrun.params(tracking.eval_params(cfg, {
            "strategy_description": strategy_cls.description,
            "eval_manifest_sha256": eval_hash,
            "fewshot_manifest_sha256": demo_hash}))
        started = time.time()
        n_ok = n_err = 0
        with pred_path.open("a", encoding="utf-8") as pf, \
                (trace_path.open("a", encoding="utf-8") if save_traces
                 else _NullFile()) as tf:
            for i, ex in enumerate(todo, 1):
                t0 = time.time()
                try:
                    res = strategy.run(ex, ctx)
                    rec = {
                        "row_index": ex.row_index,
                        "fact_id": ex.fact_id,
                        "subject": ex.subject,
                        "target": ex.target,
                        "gold": ex.label,
                        "predicted": res.prediction,
                        "correct": res.prediction == ex.label,
                        "parse_rule": res.parse_rule,
                        "ambiguity_level": ex.ambiguity_level,
                        "n_calls": res.n_calls,
                        "seconds": round(time.time() - t0, 2),
                        "status": "ok",
                    }
                    n_ok += 1
                    if save_traces:
                        tf.write(json.dumps({"row_index": ex.row_index,
                                             "trace": res.trace}) + "\n")
                except Exception as exc:                       # noqa: BLE001
                    # One bad row must not end the run: record it and continue, so a
                    # single malformed example cannot cost hours of GPU time.
                    log.error("row %s failed: %s: %s", ex.row_index,
                              type(exc).__name__, exc)
                    log.debug("%s", traceback.format_exc())
                    rec = {
                        "row_index": ex.row_index,
                        "fact_id": ex.fact_id,
                        "gold": ex.label,
                        "predicted": None,
                        "correct": False,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "seconds": round(time.time() - t0, 2),
                    }
                    n_err += 1
                pf.write(json.dumps(rec) + "\n")
                pf.flush()                      # survive a kill -9 mid-run
                if i % 10 == 0 or i == len(todo):
                    acc = n_ok and sum(
                        1 for r in _load_done(pred_path).values()
                        if r.get("correct")) / max(len(done) + i, 1)
                    log.info("  %s  %d/%d  running acc=%.1f%%",
                             cfg.run_id, i, len(todo), 100 * acc)
                    mlrun.metric("running_accuracy", 100 * acc,
                                 step=len(examples) - len(todo) + i)

        elapsed = time.time() - started
        final = _load_done(pred_path)
        summary = {
            "run_id": cfg.run_id,
            "relation": cfg.relation,
            "strategy": cfg.strategy,
            "strategy_description": strategy_cls.description,
            "seed": cfg.seed,
            "model": backend.describe(),
            "eval_manifest_sha256": eval_hash,
            "fewshot_manifest_sha256": demo_hash,
            "prompt_version": PROMPT_VERSION,
            "labels": labels,
            "n_examples": len(examples),
            "n_completed": sum(1 for r in final.values() if r.get("status") == "ok"),
            "n_failed": sum(1 for r in final.values() if r.get("status") == "error"),
            "n_unparsed": sum(1 for r in final.values()
                              if r.get("status") == "ok" and r.get("predicted") is None),
            "ran_this_session": len(todo),
            "errors_this_session": n_err,
            "elapsed_seconds": round(elapsed, 1),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (out_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _record(summary, final)
        mlrun.metrics({**tracking.eval_metrics(final, labels),
                       "n_examples": summary["n_examples"],
                       "n_completed": summary["n_completed"],
                       "n_failed": summary["n_failed"],
                       "elapsed_seconds": summary["elapsed_seconds"]})
        mlrun.artifact(out_dir / "run.json")
        mlrun.artifact(pred_path)
    log.info("%s | done: %d ok, %d failed, %d unparsed, %.1fs",
             cfg.run_id, summary["n_completed"], summary["n_failed"],
             summary["n_unparsed"], elapsed)
    return summary


class _NullFile:
    """Stand-in so the `with` statement works when traces are disabled."""
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def write(self, *_a): pass
