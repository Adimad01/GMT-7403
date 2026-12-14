"""Offline checks for step 2 (no GPU): data integrity and a mock run of every strategy."""
import os, subprocess, sys, tempfile
from pathlib import Path

STEP = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": str(STEP / "src")}


def cli(*args, env=ENV):
    return subprocess.run([sys.executable, "-m", "triplet_eval.cli", *args],
                          cwd=STEP, env=env, capture_output=True, text=True)


def test_verify():
    r = cli("verify")
    assert r.returncode == 0, r.stdout + r.stderr


def test_mock_run_every_strategy():
    with tempfile.TemporaryDirectory() as d:
        env = {**ENV, "SPATIAL_RESULTS_DIR": d}
        for s in ("zero_shot", "few_shot", "cot", "tot", "got"):
            for extra in ([], ["--kg-mode", "input"]):
                r = cli("run", "-r", "topological", "-s", s, "--backend", "mock",
                        "--limit", "3", *extra, env=env)
                assert r.returncode == 0, (s, extra, r.stdout[-500:], r.stderr[-500:])
        assert len(list(Path(d).rglob("predictions.jsonl"))) == 10


def test_splits_do_not_share_articles():
    import csv
    pages = {s: {r["pageid"] for r in csv.DictReader(open(STEP / f"data/topological/{s}.csv"))}
             for s in ("train", "val", "eval")}
    assert not pages["train"] & pages["eval"]
    assert not pages["train"] & pages["val"]
    assert not pages["val"] & pages["eval"]


if __name__ == "__main__":
    test_verify(); test_splits_do_not_share_articles(); test_mock_run_every_strategy()
    print("3/3 passed")
