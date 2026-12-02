"""Phase 1d: who can be convicted by silence?

The co-signing rule (D-01) fixed one hole and opened another. Making the requesting vehicle's
counter-signature the evidence of delivery means a vehicle that simply does not answer can
destroy an honest node's availability and timeliness scores. §9 assumes honest vehicles, and
after D-01 that assumption became load-bearing rather than incidental.

The dispute path (D-12) is the fix: the node may post its own signed completion claim, and a
one-sided receipt scores nobody. This experiment measures both sides of it.

  A  honest vehicles, blind attacker (K0)   - the world before the fix mattered
  B  honest vehicles, contesting attacker   - what contesting costs the defence
  C  selfish vehicles, dispute path OFF     - silence convicts: the hole, quantified
  D  selfish vehicles, dispute path ON      - the fix

The number that decides whether the fix works is not exposure. It is the trust of *honest*
nodes: in C they should be damaged by vehicles they cannot control, and in D they should not.

Run:  python -m experiments.phase1d_attestation
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from verisched.config import SimConfig
from verisched.enums import AttackerKnowledge, Criticality, TrustDim
from verisched.env import Simulation
from verisched.report import format_table, honest_node_trust, write_csv

SEEDS = (1, 2, 3, 4, 5, 6, 7)
RESULTS = Path(__file__).resolve().parent.parent / "results"


def run_condition(label: str, cfg: SimConfig) -> Dict[str, object]:
    rows = []
    for seed in SEEDS:
        sim = Simulation(cfg.with_seed(seed), policy_name="trust_threshold")
        result = sim.run()
        row = {**result.summary(), **honest_node_trust(sim)}
        row["flagged_nodes"] = result.flagged_nodes
        row["flagged_vehicles"] = result.flagged_vehicles
        rows.append(row)
    merged: Dict[str, object] = {"condition": label}
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] == r[key]]
        merged[key] = statistics.fmean(values) if values else float("nan")
    return merged


def main() -> int:
    # This experiment studies the detector, so it switches it on explicitly rather than
    # relying on the default, which is off (D-18).
    base = replace(SimConfig(horizon_s=45.0),
                   disputes=replace(SimConfig().disputes, detector_enabled=True))
    blind = replace(base, attack=replace(base.attack, knowledge=AttackerKnowledge.K0_BLIND))
    contesting = replace(base, attack=replace(base.attack, knowledge=AttackerKnowledge.K1_MECHANISM))
    selfish = replace(contesting, vehicles=replace(base.vehicles, selfish_fraction=0.25))
    selfish_nopath = replace(selfish, disputes=replace(base.disputes, path_enabled=False))

    # A and B cannot show the isolation cost on their own: with selective targeting the
    # attacker is excluded from safety-critical work before it ever defects, so there is
    # nothing to isolate. E and F make it defect on everything it receives, which is what
    # puts a measurable number on what contesting buys the attacker.
    broad = replace(base.attack, targets=tuple(Criticality), drop_prob=0.4)
    defecting_quiet = replace(base, attack=replace(broad, contests_nondelivery=False))
    defecting_contest = replace(base, attack=replace(broad, contests_nondelivery=True))

    rows = [
        run_condition("A honest veh, K0 attacker", blind),
        run_condition("B honest veh, contesting", contesting),
        run_condition("C selfish veh, path OFF", selfish_nopath),
        run_condition("D selfish veh, path ON", selfish),
        run_condition("E broad attack, no contest", defecting_quiet),
        run_condition("F broad attack, contesting", defecting_contest),
    ]

    print("=" * 108)
    print("Attestation conditions (trust-threshold policy, 7 seeds)")
    print("=" * 108)
    print(format_table(rows, [
        ("condition", "condition", ""),
        ("sc_exposure", "SC exposure", ".1%"),
        ("sc_miss_rate", "SC miss", ".1%"),
        ("honest_avail", "honest avail", ".3f"),
        ("honest_time", "honest time", ".3f"),
        ("honest_weighted", "honest T(SC)", ".3f"),
        ("honest_below_floor", "honest<floor", ".1%"),
        ("dispute_rate", "disputes", ".1%"),
        ("flagged_honest", "bad flags", ".1f"),
        ("mean_isolation_s", "isolate s", ".2f"),
    ]))

    print()
    print("Reading it:")
    print("  A, B:   with selective targeting the attacker is excluded before it ever defects,")
    print("          so isolation time is undefined. That is the defence working, not a gap.")
    print("  C:      the hole. Honest nodes are convicted by vehicles they do not control.")
    print("          Watch honest avail and the fraction pushed below the trust floor.")
    print("  C -> D: the fix. Honest trust should recover to roughly its level in B.")
    print("  E -> F: the price. Contesting turns every scored non-delivery into an unscored")
    print("          dispute, so isolation stops depending on trust decay and starts depending")
    print("          on the detector's sample requirement. Slower isolation here is the cost")
    print("          of not convicting honest nodes by silence.")

    print()
    print("=" * 108)
    print("Sweep: how much withholding can the dispute path absorb?")
    print("=" * 108)
    sweep_rows = []
    for fraction in (0.0, 0.1, 0.25, 0.5):
        for path_on in (False, True):
            cfg = replace(
                contesting,
                vehicles=replace(base.vehicles, selfish_fraction=fraction),
                disputes=replace(base.disputes, path_enabled=path_on),
            )
            row = run_condition(f"{fraction:.0%} selfish, path {'ON ' if path_on else 'OFF'}", cfg)
            row["selfish_fraction"] = fraction
            row["path"] = "on" if path_on else "off"
            sweep_rows.append(row)
    print(format_table(sweep_rows, [
        ("condition", "condition", ""),
        ("honest_avail", "honest avail", ".3f"),
        ("honest_weighted", "honest T(SC)", ".3f"),
        ("honest_below_floor", "honest<floor", ".1%"),
        ("sc_exposure", "SC exposure", ".1%"),
        ("flagged_honest", "bad flags", ".1f"),
        ("flagged_vehicles", "veh flagged", ".1f"),
    ]))
    print()
    print("'veh flagged' should track the number of genuinely selfish vehicles (12 vehicles, so")
    print("10%/25%/50% is about 1/3/6). 'bad flags' is honest nodes convicted anyway.")
    print("Coverage — the fraction of distinct counterparties a party disputes with — is what")
    print("keeps those apart. Dispute rate alone does not: an honest vehicle served by many")
    print("attackers has a high rate too, and an earlier version of this detector convicted")
    print("8 of 12 honest vehicles at a 0% selfish fraction for exactly that reason.")

    write_csv([{k: v for k, v in r.items()} for r in rows + sweep_rows],
              RESULTS / "phase1d_attestation.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
