#!/usr/bin/env bash
# MLflow UI on the step-2 tracking store (mlflow.db + mlruns/ in 02_text_to_triplets).
#
#   bash 02_text_to_triplets/scripts/mlflow_ui.sh                       # port 5000
#   PUBLIC_HOST=hub.example.org bash 02_text_to_triplets/scripts/mlflow_ui.sh
#
# Runs MLflow through python3 -m, so ~/.local/bin need not be on PATH, and puts
# shims/ first on PYTHONPATH so the hub's broken pyspark is never imported (also
# by the server's worker processes, which inherit the environment).
#
# Behind JupyterHub (jupyter-server-proxy) the browser reaches the UI at
# <hub>/user/<name>/proxy/<port>/ and MLflow sees the hub's host name, which its
# DNS-rebinding guard refuses (HTTP 403) unless it is allowed: set PUBLIC_HOST.
cd "$(dirname "$0")/.." || exit 1
PORT="${PORT:-5000}"
export PYTHONPATH="$PWD/shims${PYTHONPATH:+:$PYTHONPATH}"
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_DISABLE_AGENT_HINT=1
EXTRA=()
if [ -n "${PUBLIC_HOST:-}" ]; then
    EXTRA=(--allowed-hosts "$PUBLIC_HOST,localhost:$PORT,127.0.0.1:$PORT"
           --cors-allowed-origins "https://$PUBLIC_HOST")
    [ -n "${JUPYTERHUB_SERVICE_PREFIX:-}" ] && \
        echo "MLflow UI: https://$PUBLIC_HOST${JUPYTERHUB_SERVICE_PREFIX%/}/proxy/$PORT/" >&2
fi
exec python3 -m mlflow ui --backend-store-uri "sqlite:///$PWD/mlflow.db" \
    --host 127.0.0.1 --port "$PORT" "${EXTRA[@]}" "$@"
