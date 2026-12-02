"""The full run for the fixed design (docs/probe-f1f2.md, 'The full run'), started only if the probe
was positive. Resumable: saved networks and saved jobs are skipped.

  1. Train 10 networks each for ours (proposed_v2) and Beta inside our scheduler (betanet_v2), with the
     fixes the probe adopted (experiments/v2_config.json), on the Stage 2 recipe and training seeds.
  2. Default world, 7 attackers, the Stage 2 test seeds, once -> results/v2_default.jsonl.

    python -u -m experiments.v2_run
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from experiments.step2 import SEVEN
from experiments.step2_main import (TRAIN_SEEDS, V2_FILE, eval_job, key, model_path, train_job)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "v2_default.jsonl"
METHODS = ("proposed_v2", "betanet_v2")
WORKERS = 10


def run(label, jobs, fn, on_done) -> None:
    print(f"{label}: {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            on_done(f.result())
            print(f"  {label} {i}/{len(jobs)} done {futs[f]}, {(time.time() - t0) / 60:.0f} min", flush=True)


def save(rows) -> None:
    with OUT.open("a") as o:
        for r in rows:
            o.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    print("fixes:", V2_FILE.read_text().strip(), flush=True)
    train = [(m, s, "cpu") for m in METHODS for s in TRAIN_SEEDS if not model_path(m, s).exists()]
    run("train", train, train_job, lambda r: None)
    done = {r["_key"] for r in map(json.loads, OUT.open())} if OUT.exists() else set()
    jobs = [("default", "-", a, m, s) for m in METHODS for a in SEVEN for s in TRAIN_SEEDS]
    jobs = [j for j in jobs if key(j) not in done]
    run("test", jobs, eval_job, save)
    print("all done", flush=True)
