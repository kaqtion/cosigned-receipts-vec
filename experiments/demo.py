"""A narrated demo of the whole system, short enough to run live.

Four acts, each answering one question a viewer will actually have:

  1. What does the world look like?     Churn, zones, task classes, who is lying.
  2. Why does the obvious answer fail?  One task, traced: the liar wins and drops it.
  3. What does the ledger record?       A real receipt, its signers, and the evidence it yields.
  4. Does any of it help?               Every scheduler on the same seeds, side by side.

Runs in about two minutes and needs no trained weights. Pass --trained to include the learned
policy (requires checkpoints/gat_mappo.pt from `phase2d_learned.py --train`).

Run:  python -u -m experiments.demo
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.env import Simulation
from verisched.report import format_table

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gat_mappo.pt"
DEMO_SEEDS = (11, 12, 13)


def rule(title: str) -> None:
    print()
    print("=" * 92)
    print(title)
    print("=" * 92)


def demo_config(dishonesty: float = 1.0, horizon: float = 45.0) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=horizon, seed=DEMO_SEEDS[0])
    cfg = replace(cfg, attack=replace(
        cfg.attack,
        lies_about_resources=True,
        queue_lie_fraction=1.0 - dishonesty,
        capability_lie_aggression=0.9 * dishonesty,
    ))
    return cfg.with_zones(n_zones=3, move_probability=0.5, trust_mode="shared")


# ---------------------------------------------------------------- act 1: the world

def act_one(cfg: SimConfig) -> None:
    rule("ACT 1  -  The world")
    churn = cfg.churn
    print(f"  {cfg.zones.n_zones} RSU zones. Each holds ~{churn.target_population} mobile compute "
          f"nodes plus {churn.n_static_nodes} fixed edge servers.")
    print(f"  Nodes arrive as a Poisson process and stay for {churn.mean_dwell_s:.0f}s on average.")
    print(f"  When one leaves it has a {cfg.zones.move_probability:.0%} chance of reappearing in")
    print(f"  another zone under the SAME identity - which is what gives the ledger something")
    print(f"  to carry.")
    print()
    print(f"  {churn.attacker_fraction:.0%} of nodes are malicious. They advertise an empty queue")
    print(f"  and the best plausible hardware, then drop the safety-critical work they attract.")
    print()
    print("  Three task classes, and the deadline is the whole difficulty:")
    for criticality, spec in cfg.tasks.classes.items():
        print(f"    {criticality.value:<16} deadline {spec.deadline_s * 1000:6.0f} ms   "
              f"{spec.share:.0%} of traffic   trust floor {spec.trust_floor:.2f}")
    obu = 30.0 / (cfg.obu_cpu_ghz * 1000.0) * 1000
    print()
    print(f"  The car's own computer takes ~{obu:.0f} ms on a safety-critical task against a "
          f"{cfg.tasks.classes[Criticality.SAFETY_CRITICAL].deadline_s * 1000:.0f} ms deadline.")
    print("  Refusing to offload is NOT a free safe option - that is the premise.")


# ---------------------------------------------------------------- act 2: the attack

def act_two(cfg: SimConfig) -> None:
    rule("ACT 2  -  Why picking the fastest-looking node fails")
    sim = Simulation(cfg.no_trust(), policy_name="mct")
    result = sim.run()

    events = [e for e in result.exposure_events][:1]
    print("  Minimum Completion Time picks whoever CLAIMS the shortest finish time.")
    print("  Here is one safety-critical task, traced:")
    print()
    if events:
        e = events[0]
        print(f"    t={e['at']:.2f}s  a safety-critical task needs a node")
        print(f"    chosen: {e['node_id']}  - it advertised the best completion time")
        print(f"    ground truth: this node is MALICIOUS (the scheduler cannot see this)")
        print(f"    it had attacked before: {'yes' if e['had_attacked'] else 'no - first offence'}")
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    print()
    print(f"  Over the whole run, with no trust at all:")
    print(f"    safety-critical tasks sent to malicious nodes : {result.safety_critical_exposure:6.1%}")
    print(f"    ...against a malicious population share of     : {cfg.churn.attacker_fraction:6.1%}")
    print(f"    deadline misses                                : {sc.deadline_miss_rate:6.1%}")
    print()
    print("  The scheduler does not merely fail to avoid liars. It SEEKS THEM OUT, because")
    print("  lying is free and the number it optimises is written by the candidate.")


# ---------------------------------------------------------------- act 3: the ledger

def act_three(cfg: SimConfig) -> None:
    rule("ACT 3  -  What the blockchain actually records")
    sim = Simulation(cfg, policy_name="trust_threshold")
    result = sim.run()
    ledger = sim.ledgers[0]

    delivered = [r for r in ledger.receipts if r.delivered]
    disputed = [r for r in ledger.receipts if r.disputed]
    print(f"  {len(ledger.receipts)} execution receipts were written. One of them:")
    print()
    if delivered:
        r = delivered[0]
        print(f"    task          {r.task_id}")
        print(f"    served by     {r.node_id}  (operator {r.subject_operator})")
        print(f"    attested by   {r.attestor_rsu_id}  (operator {r.attestor_operator})")
        print(f"    signed by     {sorted(r.signers)}")
        print(f"    status        {r.status.value}")
        print()
        print("    Note who is NOT on that list: the node being judged. It signs only its own")
        print("    advertisement. The attestor is also required to be from a different operator,")
        print("    so nobody vouches for their own.")
    print()
    print(f"  Disputed receipts (the two sides disagree, so nobody is scored): {len(disputed)}")
    print()
    print("  Ledger cost, which is why records are aggregated into one Merkle root per epoch:")
    stats = result.ledger
    hours = 3600.0 / cfg.horizon_s
    print(f"    on-chain writes   {stats.writes_submitted / cfg.horizon_s:8.1f} /s")
    print(f"    records per write {stats.records_per_write:8.1f}")
    print(f"    on-chain storage  {stats.storage_bytes * hours / 1e6:8.2f} MB/hour")
    print(f"    trust visibility  {ledger.time_to_visibility:8.2f} s  "
          f"(a defector is invisible for this long - the attack window)")

    print()
    print("  What the evidence does to a liar. Trust of nodes with a real record:")
    world: Dict = {}
    for l in sim.ledgers:
        world.update(getattr(l, "world", {}))
    groups: Dict[bool, List[float]] = {True: [], False: []}
    honesty: Dict[bool, List[float]] = {True: [], False: []}
    spec = cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
    for node_id, state in world.items():
        if state.evidence_count < 5:
            continue
        view = state.read(cfg.horizon_s)
        malicious = sim._was_malicious.get(node_id, False)
        groups[malicious].append(view.weighted(spec.trust_weights))
        honesty[malicious].append(view.values[TrustDim.HONESTY])
    for malicious, label in ((False, "honest nodes  "), (True, "malicious nodes")):
        if groups[malicious]:
            print(f"    {label}  weighted trust {statistics.fmean(groups[malicious]):.3f}   "
                  f"honesty dimension {statistics.fmean(honesty[malicious]):.3f}   "
                  f"(n={len(groups[malicious])})")
    print(f"    safety-critical trust floor is {spec.trust_floor:.2f} - below it, no critical work.")
    print()
    print("  Honesty is the dimension that catches this attack, and note where it comes from:")
    print("  the liar's cheap best-effort work, not the safety-critical tasks it is after.")


# ---------------------------------------------------------------- act 4: comparison

def act_four(cfg: SimConfig, trained: bool) -> None:
    rule("ACT 4  -  Every scheduler, same worlds, same seeds")
    rows = []
    for label, name, use_trust in (
        ("round robin", "round_robin", False),
        ("minimum completion time", "mct", False),
        ("mobility-aware", "mobility_aware", False),
        ("trust-threshold", "trust_threshold", True),
    ):
        runs = []
        for seed in DEMO_SEEDS:
            run_cfg = (cfg if use_trust else cfg.no_trust()).with_seed(seed)
            result = Simulation(run_cfg, policy_name=name).run()
            sc = result.per_class[Criticality.SAFETY_CRITICAL]
            runs.append((result.safety_critical_exposure, sc.deadline_miss_rate,
                         sc.p95_response_s * 1000))
        rows.append({"policy": label,
                     "exposure": statistics.fmean(r[0] for r in runs),
                     "miss": statistics.fmean(r[1] for r in runs),
                     "p95": statistics.fmean(r[2] for r in runs)})

    if trained and CHECKPOINT.exists():
        from verisched.learning.checkpoint import CheckpointMismatch, load_checkpoint
        from verisched.learning.model import SchedulerNet
        from verisched.learning.policy import LearnedPolicy
        try:
            net, trained_at = load_checkpoint(CHECKPOINT, SchedulerNet())
        except CheckpointMismatch as exc:
            print(f"  (learned row skipped: {exc})")
            print()
            trained = False
    if trained and CHECKPOINT.exists():
        asked = cfg.attack.capability_lie_aggression / 0.9
        if trained_at is None:
            print(f"  NOTE: {CHECKPOINT.name} records no training regime, so nothing here can")
            print(f"        confirm it was trained at dishonesty {asked:.1f}. If it was not,")
            print("        the learned row is an out-of-distribution test, not a comparison.")
            print()
        elif abs(trained_at - asked) > 0.05:
            print(f"  WARNING: these weights were trained at dishonesty {trained_at:.1f} and are")
            print(f"           being evaluated at {asked:.1f}. That is an out-of-distribution")
            print(f"           test. For a fair row, retrain:")
            print(f"             python -m experiments.phase2d_learned --train "
                  f"--dishonesty {asked:.1f}")
            print()
        runs = []
        for seed in DEMO_SEEDS:
            run_cfg = cfg.with_seed(seed)
            policy = LearnedPolicy(run_cfg, net=net, train=False, stochastic=True)
            result = Simulation(run_cfg, policy=policy).run()
            sc = result.per_class[Criticality.SAFETY_CRITICAL]
            runs.append((result.safety_critical_exposure, sc.deadline_miss_rate,
                         sc.p95_response_s * 1000))
        rows.append({"policy": "GAT + MAPPO (learned)",
                     "exposure": statistics.fmean(r[0] for r in runs),
                     "miss": statistics.fmean(r[1] for r in runs),
                     "p95": statistics.fmean(r[2] for r in runs)})
    elif trained:
        print(f"  (no checkpoint at {CHECKPOINT} - run phase2d_learned.py --train first)")
        print()

    print(format_table(rows, [
        ("policy", "scheduler", ""),
        ("exposure", "SC tasks to malicious nodes", ".2%"),
        ("miss", "SC deadline misses", ".1%"),
        ("p95", "SC p95 latency (ms)", ".1f"),
    ]))
    print()
    print("  Round robin is the floor: it reads nothing, so its exposure is just the malicious")
    print("  share of the population. Any scheduler worse than that is being actively steered.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", action="store_true",
                        help="include the learned policy (needs a checkpoint)")
    parser.add_argument("--dishonesty", type=float, default=1.0,
                        help="1.0 = claims an empty queue; 0.2 = a mild exaggeration")
    args = parser.parse_args()

    cfg = demo_config(args.dishonesty)
    print()
    print("  VeriSched-VEC  -  trust-aware scheduling when node state is self-reported")
    print(f"  dishonesty level {args.dishonesty:.1f}   "
          f"({'claims an empty queue' if args.dishonesty > 0.8 else 'a mild exaggeration'})")

    act_one(cfg)
    act_two(cfg)
    act_three(cfg)
    act_four(cfg, args.trained)

    rule("Summary")
    print("  1. Node state is self-reported, so a latency-optimising scheduler selects FOR liars.")
    print("  2. The ledger records who promised what and who actually delivered, signed by")
    print("     parties that cannot author their own verdict.")
    print("  3. Honesty - promised versus delivered - is what catches the attack, and it is")
    print("     bought with cheap traffic.")
    print("  4. A learned scheduler that SCORES on trust beats every heuristic in the regime")
    print("     where the lie is subtle enough that a threshold cannot separate the two groups.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
