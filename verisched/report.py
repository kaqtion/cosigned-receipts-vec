"""Multi-seed runs and text tables.

Single-seed results are not evidence, so nothing here returns one number without also
returning the spread across seeds.
"""

from __future__ import annotations

import csv
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.env import Simulation
from verisched.metrics import RunResult


def _run_one(args) -> RunResult:
    cfg, policy_name, seed = args
    return Simulation(cfg.with_seed(seed), policy_name=policy_name).run()


def run_seeds(cfg: SimConfig, policy_name: str, seeds: Sequence[int],
              parallel: bool = True) -> List[RunResult]:
    """Runs across seeds, in parallel by default.

    Seeds are fully independent and each run is deterministic from its seed, so this is
    embarrassingly parallel and the results are identical either way. Callers on Windows must
    be under an ``if __name__ == "__main__"`` guard, which the experiment modules are.
    """
    work = [(cfg, policy_name, seed) for seed in seeds]
    if not parallel or len(work) < 2:
        return [_run_one(w) for w in work]
    workers = min(len(work), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_one, work))


def aggregate(results: Sequence[RunResult]) -> Dict[str, float]:
    """Mean of each summary key, plus a _sd companion so variance is never hidden."""
    keys = results[0].summary().keys()
    out: Dict[str, float] = {}
    for key in keys:
        values = [r.summary()[key] for r in results]
        finite = [v for v in values if v == v]  # drop NaN (e.g. nothing isolated)
        out[key] = statistics.fmean(finite) if finite else float("nan")
        out[key + "_sd"] = statistics.pstdev(finite) if len(finite) > 1 else 0.0
    return out


Column = Tuple[str, str, str]  # key, header, format spec


def format_table(rows: Iterable[Dict[str, object]], columns: Sequence[Column]) -> str:
    rows = list(rows)
    widths = []
    cells: List[List[str]] = []
    for row in rows:
        line = []
        for key, header, spec in columns:
            value = row.get(key, "")
            if isinstance(value, float) and value != value:
                text = "--"
            elif isinstance(value, (int, float)) and spec:
                text = format(value, spec)
            else:
                text = str(value)
            line.append(text)
        cells.append(line)
    for i, (_, header, _) in enumerate(columns):
        widths.append(max([len(header)] + [len(c[i]) for c in cells]) if cells else len(header))

    head = "  ".join(h.rjust(w) for (_, h, _), w in zip(columns, widths))
    rule = "  ".join("-" * w for w in widths)
    body = "\n".join("  ".join(c.rjust(w) for c, w in zip(line, widths)) for line in cells)
    return f"{head}\n{rule}\n{body}"


def write_csv(rows: Sequence[Dict[str, object]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return path
    # Union of keys: sweep rows carry extra columns that the headline rows do not.
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def honest_node_trust(sim: Simulation) -> Dict[str, float]:
    """Mean trust of nodes that never misbehaved: the collateral-damage measure.

    Covers every node ever registered, not just the survivors. A departed node's record is
    still on the ledger and still counts, and keying off the live population would make the
    number depend on which nodes a particular seed happened to leave standing.
    """
    dims = {TrustDim.AVAILABILITY: [], TrustDim.TIMELINESS: [], TrustDim.HONESTY: []}
    weighted: List[float] = []
    spec = sim.cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
    world = {}
    for ledger in sim.ledgers:
        world.update(getattr(ledger, "world", {}))
    for node_id, state in world.items():
        if sim._was_malicious.get(node_id, False) or state.evidence_count < 4:
            continue
        view = state.read(sim.cfg.horizon_s)
        for dim in dims:
            dims[dim].append(view.values[dim])
        weighted.append(view.weighted(spec.trust_weights))
    if not weighted:
        nan = float("nan")
        return {"honest_avail": nan, "honest_time": nan, "honest_weighted": nan,
                "honest_below_floor": nan}
    return {
        "honest_avail": statistics.fmean(dims[TrustDim.AVAILABILITY]),
        "honest_time": statistics.fmean(dims[TrustDim.TIMELINESS]),
        "honest_weighted": statistics.fmean(weighted),
        "honest_below_floor": sum(1 for w in weighted if w < spec.trust_floor) / len(weighted),
    }


def classify_exposure(event: Dict[str, object], floor: float, graduation_u: float) -> str:
    """Why one safety-critical task reached a malicious node despite the gates.

    Ordered so the first applicable reason wins, cheapest explanation first. A node on its
    first offence could not have been caught by anything - that is not a defence failure and
    must not be pooled with one.
    """
    if not event["has_record"]:
        return "no ledger record"
    if not event["had_attacked"]:
        return "first offence"
    since = event["since_first_attack"]
    if since is not None and since < float(event["visibility_lag"]):
        return "inside staleness window"
    if float(event["uncertainty"]) > graduation_u:
        return "probationary, thin evidence"
    trust = event["weighted_trust"]
    if trust is not None and float(trust) >= floor:
        return "trust recovered above floor"
    return "other"


# Two-sided 95% t critical values by degrees of freedom. Small table rather than a SciPy
# dependency, since the seed counts here are always small and fixed.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 24: 2.064, 29: 2.045}


def _t_critical(df: int) -> float:
    if df in _T95:
        return _T95[df]
    for key in sorted(_T95):
        if key >= df:
            return _T95[key]
    return 1.96


def paired_ci(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired 95% confidence interval on the mean of (a - b).

    Paired because both arms run the same seeds against the same streams (D-15), so seed
    variance cancels and the difference is the thing being measured. A sign that repeats across
    seeds is not evidence on its own - an interval that excludes zero is.
    """
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean = statistics.fmean(diffs) if n else float("nan")
    if n < 2:
        return {"mean": mean, "lo": float("nan"), "hi": float("nan"), "significant": False}
    se = statistics.stdev(diffs) / math.sqrt(n)
    half = _t_critical(n - 1) * se
    lo, hi = mean - half, mean + half
    return {"mean": mean, "lo": lo, "hi": hi, "significant": lo > 0 or hi < 0}
