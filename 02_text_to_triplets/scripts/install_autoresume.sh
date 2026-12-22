#!/usr/bin/env bash
# Make step-2 runs restart by themselves when the JupyterHub server starts again.
#
#   bash 02_text_to_triplets/scripts/install_autoresume.sh      # once
#
# Adds a short block to ~/.jupyter/jupyter_server_config.py (and the older
# jupyter_notebook_config.py), which Jupyter runs every time your server starts.
# The block runs the command saved in ~/.step2_autoresume by run_all.sh, if any,
# in the background. run_all.sh removes that file when the plan is finished, so
# afterwards nothing is started. Remove the block between the two marker lines to undo.
set -eu
mkdir -p "$HOME/.jupyter"
BEGIN="# >>> step2 autoresume >>>"
for f in "$HOME/.jupyter/jupyter_server_config.py" "$HOME/.jupyter/jupyter_notebook_config.py"; do
    touch "$f"
    if grep -qF "$BEGIN" "$f"; then echo "already installed in $f"; continue; fi
    cat >> "$f" <<'PY'
# >>> step2 autoresume >>>
def _step2_autoresume():
    import os, subprocess, threading, time
    note = os.path.expanduser("~/.step2_autoresume")
    if not os.path.exists(note):
        return
    def later():
        time.sleep(30)     # let the server finish starting
        subprocess.Popen(["bash", note], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    threading.Thread(target=later, daemon=True).start()
try:
    _step2_autoresume()
except Exception:
    pass
# <<< step2 autoresume <<<
PY
    echo "installed in $f"
done
