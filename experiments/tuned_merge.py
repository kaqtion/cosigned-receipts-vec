"""The Stage 2 analysis on the tuned gates (docs/tuning-plan.md section 4, point 4).

Stage 2's rows, with every cell that the tuned reruns repeated swapped for its tuned rows: ours and Beta inside
our scheduler in default, 10% and 40% attackers; the cells that share our gate (per-RSU, no-GNN, scalar,
short stays, selective). Cells that don't use the tuned gate keep their Stage 2 rows (no-trust, rule, plain
Beta, MCT). A tuned cell is swapped in only when complete (every network, every test seed). A3 settings are
not swapped (their tuned arms differ from Stage 2's); they are analysed by experiments/tuned_report.py.

    python -m experiments.tuned_merge     -> results/step2_tuned.jsonl, results/step2_tuned_report.txt
"""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWAP_SETTINGS = {"default", "att10", "att40", "shortstay", "selective"}
OUT = ROOT / "results" / "step2_tuned.jsonl"
REPORT = ROOT / "results" / "step2_tuned_report.txt"


def cell(r):
    return r["setting"], r["arm"], r["attack"], r["method"]


def main():
    old = [json.loads(l) for l in open(ROOT / "results" / "step2_stage2.jsonl", encoding="utf-8")]
    new = [json.loads(l) for l in open(ROOT / "results" / "tuned_runs.jsonl", encoding="utf-8")]
    want = collections.Counter(cell(r) for r in old)
    got = collections.defaultdict(list)
    for r in new:
        if r["setting"] in SWAP_SETTINGS and cell(r) in want:
            got[cell(r)].append(r)
    swap = {c for c, rows in got.items() if len(rows) == want[c]}
    partial = sorted(c for c in got if c not in swap)
    rows = [r for r in old if cell(r) not in swap] + [r for c in swap for r in got[c]]
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    head = [f"Stage 2 analysis on tuned gates: {len(swap)} cells swapped for their tuned rows "
            f"({sum(want[c] for c in swap)} runs); {len(partial)} tuned cells incomplete, kept as Stage 2."]
    head += ["  incomplete: " + "|".join(c) for c in partial]
    head += ["  tuned methods by setting: " + ", ".join(
        f"{s}: {sorted({c[3] for c in swap if c[0] == s})}" for s in sorted(SWAP_SETTINGS))]
    rep = subprocess.run([sys.executable, "-m", "experiments.step2_report"], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8", env={**os.environ, "STEP2_ROWS": str(OUT),
                                                          "PYTHONIOENCODING": "utf-8"})
    if rep.returncode:
        sys.exit(rep.stderr)
    REPORT.write_text("\n".join(head) + "\n\n" + rep.stdout, encoding="utf-8")
    print("\n".join(head))


if __name__ == "__main__":
    main()
