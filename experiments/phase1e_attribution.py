"""Phase 1e: is it trust, or is it the detector? (D-16)

Two independent mechanisms exclude a malicious fog node from safety-critical work: the trust
gate (weighted trust below floor, or a recorded violation) and the dispute detector (coverage
flagging). With both on, every exposure number is the product of both and nothing says which
did the work. That matters before anything is built on top: the project's claim is about
*trust*, and if the detector is carrying the result the framing is wrong.

The clean arms use **minimum completion time** as the base policy. Its ranking never reads
trust, so switching the gates changes eligibility and nothing else, and any difference between
arms is attributable to the gate.

Three cuts, because one point does not settle it:

  A  dishonesty d = 0.2, 0.4, 0.6, 1.0. The first version ran only at d = 1.0 - the cliff,
     where the honesty signal is at its strongest and trust is most flattered.
  B  cost columns everywhere. Exposure alone is gameable by exclusion: a gate that refuses
     everything scores perfectly and misses every deadline.
  C  25% withholding vehicles. Here the detector has a different job - restoring the evidence
     stream of honest nodes - and it is measured on honest availability and the false
     below-floor rate rather than on exposure.

Run:  python -m experiments.phase1e_attribution
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation
from verisched.report import (
    classify_exposure,
    format_table,
    honest_node_trust,
    write_csv,
)

SEEDS = (1, 2, 3, 4, 5, 6, 7)
RESULTS = Path(__file__).resolve().parent.parent / "results"

ARMS = (
    ("neither (control)", False, False),
    ("trust gate only", True, False),
    ("detector only", False, True),
    ("both (as shipped)", True, True),
)


def with_dishonesty(cfg: SimConfig, d: float) -> SimConfig:
    return replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=d > 0.0,
        queue_lie_fraction=1.0 - d,
        capability_lie_aggression=0.9 * d,
    ))


def arm(cfg: SimConfig, policy: str, trust_gate: bool, detector: bool) -> Dict[str, object]:
    cfg = replace(
        cfg,
        trust_floor_enabled=trust_gate,
        disputes=replace(cfg.disputes, detector_enabled=detector),
    )
    rows: List[Dict[str, float]] = []
    events: List[Dict[str, object]] = []
    for seed in SEEDS:
        sim = Simulation(cfg.with_seed(seed), policy_name=policy)
        result = sim.run()
        rows.append({**result.summary(), **honest_node_trust(sim)})
        events.extend(result.exposure_events)
    merged: Dict[str, object] = {}
    for key in rows[0]:
        values = [r[key] for r in rows if isinstance(r[key], (int, float)) and r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")
    merged["_sd_exposure"] = statistics.pstdev([r["sc_exposure"] for r in rows])
    merged["_events"] = events
    return merged


def main() -> int:
    base = SimConfig(horizon_s=45.0)
    spec = base.tasks.classes[Criticality.SAFETY_CRITICAL]
    all_rows: List[Dict[str, object]] = []

    # -- Cut A + B: dishonesty levels, with cost columns -------------------------------------
    print("=" * 112)
    print("Cut A/B: all four arms across dishonesty, with cost columns (base policy: MCT)")
    print("Exposure alone is gameable by exclusion, so miss rate, tail latency and local")
    print("fallback sit beside it in every row.")
    print("=" * 112)
    rows = []
    for d in (0.2, 0.4, 0.6, 1.0):
        for label, trust_gate, detector in ARMS:
            stats = arm(with_dishonesty(base, d), "mct", trust_gate, detector)
            rows.append({"d": d, "arm": label, "cut": "dishonesty", **stats})
    print(format_table(rows, [
        ("d", "d", ".1f"),
        ("arm", "arm", ""),
        ("sc_exposure", "SC exposure", ".1%"),
        ("_sd_exposure", "+/-", ".3f"),
        ("sc_miss_rate", "SC miss", ".1%"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
        ("local_fallback", "local", ".1%"),
    ]))
    print()
    for d in (0.2, 0.4, 0.6, 1.0):
        at = {r["arm"]: r for r in rows if r["d"] == d}
        control = at["neither (control)"]["sc_exposure"]
        trust_only = at["trust gate only"]["sc_exposure"]
        both = at["both (as shipped)"]["sc_exposure"]
        det_only = at["detector only"]["sc_exposure"]
        share = (control - trust_only) / max(control - both, 1e-9)
        print(f"  d={d:.1f}  control {control:5.1%} | trust-only {trust_only:5.1%} | "
              f"detector-only {det_only:5.1%} | both {both:5.1%} | trust explains {share:5.0%}")
    print()
    print("  The mild-lie end is the test that matters. If trust-only loses its lead at d=0.2")
    print("  while the detector holds, the mechanism the project claims is the weaker one")
    print("  exactly where the hand-written threshold was already weakest.")

    # -- Cut C: withholding vehicles ----------------------------------------------------------
    print()
    print("=" * 112)
    print("Cut C: 25% withholding vehicles (base policy: MCT, d = 1.0)")
    print("Here the detector's job is not exclusion. A flagged vehicle's silence stops counting,")
    print("which restores the evidence stream of every honest node it was neutralising - so the")
    print("detector is measured on honest availability and the false below-floor rate.")
    print("=" * 112)
    selfish = replace(base, vehicles=replace(base.vehicles, selfish_fraction=0.25))
    c_rows = []
    for label, trust_gate, detector in ARMS:
        stats = arm(with_dishonesty(selfish, 1.0), "mct", trust_gate, detector)
        c_rows.append({"arm": label, "cut": "selfish_vehicles", "d": 1.0, **stats})
    print(format_table(c_rows, [
        ("arm", "arm", ""),
        ("sc_exposure", "SC exposure", ".1%"),
        ("sc_miss_rate", "SC miss", ".1%"),
        ("sc_p95_ms", "SC p95 ms", ".1f"),
        ("local_fallback", "local", ".1%"),
        ("honest_avail", "honest avail", ".3f"),
        ("honest_below_floor", "honest<floor", ".1%"),
        ("graduation_rate", "graduated", ".0%"),
    ]))
    print()
    trust_only = next(r for r in c_rows if r["arm"] == "trust gate only")
    both = next(r for r in c_rows if r["arm"] == "both (as shipped)")
    print(f"  trust-only    below floor {trust_only['honest_below_floor']:.1%}  "
          f"miss {trust_only['sc_miss_rate']:.1%}  local {trust_only['local_fallback']:.1%}")
    print(f"  both          below floor {both['honest_below_floor']:.1%}  "
          f"miss {both['sc_miss_rate']:.1%}  local {both['local_fallback']:.1%}")

    # -- Residual characterisation -------------------------------------------------------------
    print()
    print("=" * 112)
    print("The residual: why safety-critical tasks still reach malicious nodes (both gates on)")
    print("=" * 112)
    for d in (0.2, 1.0):
        events = next(r for r in rows if r["d"] == d and r["arm"] == "both (as shipped)")["_events"]
        if not events:
            print(f"  d={d:.1f}: no exposure events")
            continue
        counts = Counter(classify_exposure(e, spec.trust_floor, base.trust.uncertainty_graduation)
                         for e in events)
        total = sum(counts.values())
        print(f"  d={d:.1f}  {total} events over {len(SEEDS)} seeds")
        for reason, n in counts.most_common():
            print(f"      {reason:<30} {n:4d}  {n / total:5.1%}")
    print()
    print("  'First offence' is not a defence failure: a node that has never defected has")
    print("  generated no evidence anyone could have acted on, and no reputation system can")
    print("  catch it. It bounds what trust can achieve at all. 'Inside staleness window' is")
    print("  the ledger's write latency, and is reducible by shortening the epoch. Only")
    print("  'recovered above floor' points at the decay parameters.")

    write_csv([{k: v for k, v in r.items() if k != "_events"} for r in rows + c_rows],
              RESULTS / "phase1e_attribution.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
