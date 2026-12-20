"""Stand-in that makes ``import pyspark`` fail cleanly.

The JupyterHub image ships a pyspark in /opt/conda that crashes on import under
Python 3.10 with a TypeError (its bundled cloudpickle predates 3.10). MLflow
probes for pyspark with ``try: import pyspark / except ImportError``, so the
TypeError escapes and takes ``import mlflow`` down. Putting this folder first on
PYTHONPATH turns the probe into the ImportError MLflow expects. Nothing in this
project uses Spark. scripts/mlflow_ui.sh does this for the MLflow UI;
triplet_eval.tracking does the same inside the pipeline.
"""
raise ImportError("pyspark is disabled in this project (see shims/pyspark/__init__.py)")
