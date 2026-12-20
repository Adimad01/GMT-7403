"""MLflow tracking: parameters, metrics and artifacts of every run, and a model
registry for the LoRA adapters.

What is logged
--------------
* evaluation cell (``cli run``): one MLflow run per cell, in the experiment
  ``step2/<relation>/<eval set>``. Parameters are the full RunConfig and
  ModelConfig plus the prompt version, excluded labels and manifest hashes;
  metrics are the same numbers ``cli report`` prints (accuracy, accuracy by
  fact, macro-F1, unparsed rate, per-level accuracy, per-label F1); the cell's
  ``run.json`` and ``predictions.jsonl`` are attached as artifacts.
* fine-tune (``cli finetune``): one MLflow run per adapter, in
  ``step2/<relation>/finetune``. Parameters are the FinetuneConfig, metrics the
  training loss curve. Every epoch snapshot is registered as a new version of
  the model ``triplet-<adapter folder>-lora`` (e.g. triplet-topological-lora), tagged
  with its epoch, so the epoch that scores best can be promoted with an alias.

Where it goes
-------------
By default a SQLite database ``02_text_to_triplets/mlflow.db`` and an artifact
folder ``02_text_to_triplets/mlruns/`` next to it; both are gitignored. Set
``MLFLOW_TRACKING_URI`` to send everything to a tracking server instead.

Switching it off
----------------
``SPATIAL_MLFLOW=0``, or simply not installing mlflow. Tracking must never cost
a run: every call is guarded, and a failure is logged as a warning and the run
goes on. The experiment ledger (experiments/ledger.jsonl) stays the record of
last resort, because it is committed and MLflow's store is not.

Resume
------
The JupyterHub server is stopped roughly hourly, so a cell or a fine-tune is
often finished across several sessions. The MLflow run id is written next to
the results (``mlflow_run_id`` in the cell directory, ``mlflow_run_id`` in
trainer_state.json) and the next session reopens the same MLflow run instead of
starting a second one.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import REPO_ROOT

log = logging.getLogger(__name__)

DB_PATH = REPO_ROOT / "mlflow.db"
ARTIFACT_ROOT = REPO_ROOT / "mlruns"
RUN_ID_FILE = "mlflow_run_id"

# MLflow 3 reports usage to its own servers by default. Nothing about these
# experiments should leave the machine unless a tracking server is named.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _hide_broken_pyspark() -> None:
    """Keep a pyspark that crashes on import from taking MLflow down with it.

    MLflow probes for pyspark inside ``try/except ImportError``. The pyspark in
    the JupyterHub image raises TypeError on Python 3.10 instead, which escapes
    the probe and breaks ``import mlflow``. A ``None`` entry in sys.modules makes
    any later ``import pyspark`` raise ImportError, which MLflow handles.
    """
    if "pyspark" in sys.modules and sys.modules["pyspark"] is not None:
        return
    try:
        import pyspark  # noqa: F401
    except ImportError:
        pass
    except Exception as exc:                              # noqa: BLE001
        for name in [m for m in sys.modules if m == "pyspark" or m.startswith("pyspark.")]:
            del sys.modules[name]
        sys.modules["pyspark"] = None
        log.debug("pyspark is broken (%s: %s); hidden from MLflow",
                  type(exc).__name__, exc)


def enabled() -> bool:
    if os.environ.get("SPATIAL_MLFLOW", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    _hide_broken_pyspark()
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    except Exception as exc:                              # noqa: BLE001
        log.warning("mlflow is installed but cannot be imported (%s: %s); "
                    "running without tracking", type(exc).__name__, exc)
        return False
    return True


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{DB_PATH}"


def _mlflow():
    _hide_broken_pyspark()
    import mlflow
    mlflow.set_tracking_uri(tracking_uri())
    return mlflow


def _experiment(name: str) -> str:
    """The experiment's id, created on first use.

    With a database store MLflow would otherwise put the artifacts in
    ./mlruns relative to wherever the command was launched, which on the hub
    is sometimes ~ and sometimes the step folder.
    """
    mlflow = _mlflow()
    exp = mlflow.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    loc = None
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        loc = (ARTIFACT_ROOT / name.replace("/", "_")).as_uri()
    return mlflow.create_experiment(name, artifact_location=loc)


def _flat(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = ",".join(map(str, v))
        else:
            out[key] = v
    return out


def _safe_key(s: str) -> str:
    """MLflow keys allow letters, digits, _ - . / and spaces."""
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in s)


class Run:
    """A thin, failure-proof handle on one active MLflow run (or none)."""

    def __init__(self, active=None):
        self._run = active

    def __bool__(self) -> bool:
        return self._run is not None

    @property
    def id(self) -> str | None:
        return self._run.info.run_id if self._run else None

    def _call(self, what: str, fn, *a, **k):
        if not self._run:
            return None
        try:
            return fn(*a, **k)
        except Exception as exc:                          # noqa: BLE001
            log.warning("mlflow: could not %s: %s", what, exc)
            return None

    def params(self, params: dict) -> None:
        if not self._run:                 # tracking off or mlflow absent
            return
        mlflow = _mlflow()
        flat = {_safe_key(k): ("" if v is None else str(v)[:6000])
                for k, v in _flat(params).items()}
        # A resumed run already holds its parameters, and MLflow refuses to
        # overwrite one with a different value. Log only the ones not yet there.
        have = self._call("read params",
                          lambda: mlflow.get_run(self.id).data.params) or {}
        new = {k: v for k, v in flat.items() if k not in have}
        changed = sorted(k for k, v in flat.items() if k in have and have[k] != v)
        if changed:
            log.warning("mlflow: run %s was started with other values for %s; "
                        "keeping the first ones", self.id, ", ".join(changed))
        if new:
            self._call("log params", mlflow.log_params, new)

    def metric(self, key: str, value, step: int | None = None) -> None:
        if value is None or not self._run:
            return
        mlflow = _mlflow()
        self._call("log metric", mlflow.log_metric, _safe_key(key), float(value), step=step)

    def metrics(self, values: dict, step: int | None = None) -> None:
        if not self._run:                 # tracking off or mlflow absent
            return
        mlflow = _mlflow()
        clean = {_safe_key(k): float(v) for k, v in values.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if clean:
            self._call("log metrics", mlflow.log_metrics, clean, step=step)

    def tags(self, tags: dict) -> None:
        if not self._run:
            return
        mlflow = _mlflow()
        self._call("set tags", mlflow.set_tags,
                   {k: "" if v is None else str(v) for k, v in tags.items()})

    def artifact(self, path: Path, subdir: str | None = None) -> None:
        if not self._run or not Path(path).exists():
            return
        mlflow = _mlflow()
        fn = mlflow.log_artifacts if Path(path).is_dir() else mlflow.log_artifact
        self._call(f"log artifact {path}", fn, str(path), subdir)


@contextmanager
def start(experiment: str, run_name: str, id_file: Path | None = None,
          resume_id: str | None = None, tags: dict | None = None) -> Iterator[Run]:
    """Open (or reopen) an MLflow run for the duration of the block.

    Yields a Run that is falsy when tracking is off or unavailable; every
    method on it is then a no-op, so callers need no ``if`` of their own.
    """
    if not enabled():
        yield Run(None)
        return
    mlflow = None
    active = None
    try:
        mlflow = _mlflow()
        exp_id = _experiment(experiment)
        if resume_id is None and id_file is not None and id_file.exists():
            resume_id = id_file.read_text(encoding="utf-8").strip() or None
        if resume_id:
            try:
                active = mlflow.start_run(run_id=resume_id)
                log.info("mlflow: resuming run %s", resume_id)
            except Exception as exc:                      # noqa: BLE001
                # The store was moved or wiped: start afresh rather than fail.
                log.warning("mlflow: could not resume run %s (%s); starting a new one",
                            resume_id, exc)
                active = None
        if active is None:
            active = mlflow.start_run(experiment_id=exp_id, run_name=run_name,
                                      tags=tags or {})
            log.info("mlflow: run %s in experiment %r (%s)",
                     active.info.run_id, experiment, tracking_uri())
        if id_file is not None:
            id_file.parent.mkdir(parents=True, exist_ok=True)
            id_file.write_text(active.info.run_id + "\n", encoding="utf-8")
    except Exception as exc:                              # noqa: BLE001
        log.warning("mlflow: tracking disabled for this run: %s", exc)
        active = None

    status = "FINISHED"
    try:
        yield Run(active)
    except BaseException:
        # KeyboardInterrupt and a hub cull are not failures of the experiment:
        # the run resumes later. Mark it KILLED so the UI says it stopped.
        status = "KILLED"
        raise
    finally:
        if active is not None:
            try:
                mlflow.end_run(status=status)
            except Exception as exc:                      # noqa: BLE001
                log.warning("mlflow: could not close run: %s", exc)


# --- evaluation cells -------------------------------------------------------

def eval_experiment(relation: str) -> str:
    from .config import EVAL_SET
    return f"step2/{relation}/{EVAL_SET}"


def eval_params(cfg, summary_like: dict) -> dict:
    from .config import EVAL_SET, LABELS_EXCLUDE, PROMPT_VERSION, RESULTS_DIR
    return {
        "relation": cfg.relation,
        "strategy": cfg.strategy,
        "seed": cfg.seed,
        "eval_set": EVAL_SET,
        "results_dir": RESULTS_DIR.name,
        "prompt_version": PROMPT_VERSION,
        "labels_excluded": ",".join(LABELS_EXCLUDE),
        "limit": cfg.limit,
        "rows": cfg.rows,
        "model": cfg.model.as_dict(),
        **summary_like,
    }


def adapter_tags(adapter: str | None) -> dict:
    """Which registered model version a fine-tuned evaluation used.

    finetune writes ``mlflow_model.json`` into each adapter directory it
    registers; reading it back here ties the evaluation run to that version.
    """
    if not adapter:
        return {}
    p = Path(adapter)
    if not p.is_absolute():
        p = REPO_ROOT / p
    meta = p / "mlflow_model.json"
    if not meta.exists():
        return {"adapter": adapter}
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return {"adapter": adapter}
    return {"adapter": adapter, "registered_model": m.get("name"),
            "registered_model_version": m.get("version"),
            "finetune_run_id": m.get("run_id")}


def eval_metrics(final: dict, labels: list[str]) -> dict:
    from .metrics import compute
    try:
        m = compute(list(final.values()), labels)
    except Exception as exc:                              # noqa: BLE001
        log.warning("mlflow: could not compute metrics: %s", exc)
        return {}
    if not m.get("n"):
        return {}
    out = {k: m[k] for k in ("n", "accuracy", "accuracy_by_fact", "macro_f1",
                             "unparsed", "unparsed_rate", "n_unique_facts")}
    out["accuracy_ci95_low"], out["accuracy_ci95_high"] = m["accuracy_ci95"]
    for lvl, v in m["per_level"].items():
        out[f"accuracy.level.{lvl}"] = v["accuracy"]
    for lab, v in m["per_label"].items():
        if v["support"]:
            out[f"f1.{lab}"] = v["f1"]
            out[f"recall.{lab}"] = v["recall"]
    return out


# --- fine-tuning and the model registry -------------------------------------

def finetune_experiment(relation: str) -> str:
    return f"step2/{relation}/finetune"


def registered_name(adapter_dir_name: str) -> str:
    """One registered model per adapter folder (finetune.adapter_name), e.g.
    triplet-topological-lora, triplet-topological_kg-lora,
    triplet-topological_trigger_disjoint_v2_kgfull-lora."""
    return f"triplet-{adapter_dir_name}-lora"


def register_adapter(run: Run, adapter_dir: Path, name: str, base_model: str,
                     epoch: int | None, extra_tags: dict | None = None) -> dict | None:
    """Log an adapter directory as an MLflow model and register it as a new version.

    The logged model is a pyfunc (triplet_eval/mlflow_model.py) that loads the
    base model and attaches the adapter, so ``mlflow.pyfunc.load_model(
    "models:/<name>/<version>")`` gives a model that answers prompts. Only the
    adapter's own files are stored (about 16 MB); the base model is fetched from
    the Hugging Face hub by id, as everywhere else in the pipeline.
    """
    if not run:
        return None
    mlflow = _mlflow()
    files = {p.name for p in adapter_dir.iterdir() if p.is_file()}
    if "adapter_config.json" not in files:
        log.warning("mlflow: %s holds no adapter_config.json; not registered", adapter_dir)
        return None
    # Only what PEFT needs to load the adapter: not the optimiser, not the
    # trainer state, not the epoch sub-folders.
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="mlflow_adapter_"))
    stage = tmp / "adapter"
    stage.mkdir()
    try:
        for f in files:
            if f.startswith("adapter_") or f in ("README.md",):
                shutil.copy2(adapter_dir / f, stage / f)
        info = mlflow.pyfunc.log_model(
            name="adapter" if epoch is None else f"adapter_epoch{epoch}",
            python_model=str(Path(__file__).with_name("mlflow_model.py")),
            artifacts={"adapter": str(stage)},
            model_config={"base_model": base_model},
            pip_requirements=["transformers>=4.55,<5", "peft>=0.11,<1",
                              "accelerate>=1.0,<2", "torch"],
            registered_model_name=name,
        )
    except Exception as exc:                              # noqa: BLE001
        log.warning("mlflow: could not register %s: %s", adapter_dir, exc)
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    version = getattr(info, "registered_model_version", None)
    meta = {"name": name, "version": version, "run_id": run.id,
            "model_uri": f"models:/{name}/{version}" if version else info.model_uri,
            "epoch": epoch, "tracking_uri": tracking_uri()}
    if version:
        try:
            client = mlflow.MlflowClient()
            for k, v in {"epoch": epoch, "base_model": base_model,
                         **(extra_tags or {})}.items():
                if v is not None:
                    client.set_model_version_tag(name, str(version), k, str(v))
        except Exception as exc:                          # noqa: BLE001
            log.warning("mlflow: could not tag %s v%s: %s", name, version, exc)
    (adapter_dir / "mlflow_model.json").write_text(json.dumps(meta, indent=2),
                                                   encoding="utf-8")
    log.info("mlflow: registered %s version %s (%s)", name, version, adapter_dir)
    return meta
