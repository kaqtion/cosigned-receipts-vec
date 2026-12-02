"""Watch a node earn the right to do safety-critical work, event by event.

The other experiments print aggregates. This one narrates a single run as it unfolds: nodes
joining below the bar, doing the cheap work that is all they are trusted with, accumulating
evidence they did not write about themselves, and - if they behave - crossing the safety-critical
threshold and being handed the first critical task they have earned.

The shape of the run is set by one constraint: a node has to live long enough to climb. Trust is
deliberately slow to earn (delta_up = 0.06 against delta_down = 0.35), so at the default 20s mean
dwell almost nobody does. Here nodes stay ~120s, which makes the on-ramp visible at all. That is
a legibility choice and it is a real departure from the measured configuration - no number
printed here should be quoted. `phase5_onramp.py` is where the claims live.

One node is followed in full detail. Everything else is summarised, because at 24 tasks/second a
complete trace is not something a person can read.

Run:  python -u -m experiments.live
      python -u -m experiments.live --delay 0.02      # slow it down for an audience
      python -u -m experiments.live --policy mct      # no trust at all: watch the liars win
      python -u -m experiments.live --quick           # the old short run, safety-critical only
      python -u -m experiments.live --eligibility lcb # make the bar cost real evidence

A thing this demo exposes, and worth knowing before quoting it: nodes clear the safety-critical
bar on a median of 9 pieces of evidence - three completed tasks. That looks far too cheap, and
the uncertainty-aware `--eligibility lcb` mode raises it to 19-22. But tightening it buys
nothing: attackers clear the bar in *neither* mode, because the permanent violation record
excludes them independently of their score. All the stricter setting does is keep honest nodes
waiting, and safety-critical deadline misses go from 11.6% to 18-24% as work falls back on the
car. Exposure stays at 0.00% throughout.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import replace
from typing import Dict, List, Optional

from verisched.config import SimConfig
from verisched.enums import Criticality, Outcome
from verisched.env import Simulation

CLASS_TAG = {
    Criticality.SAFETY_CRITICAL: "SAFETY",
    Criticality.EFFICIENCY: "effic.",
    Criticality.BEST_EFFORT: "best-e",
}
OUTCOME_MARK = {
    Outcome.COMPLETED: ("ok  ", "delivered on time"),
    Outcome.LATE: ("LATE", "delivered after the deadline"),
    Outcome.DROPPED: ("DROP", "never came back"),
    Outcome.ORPHANED: ("GONE", "node left mid-task"),
    Outcome.CORRUPTED: ("BAD ", "wrong result, on time"),
}


def onramp_world(dishonesty: float = 1.0) -> SimConfig:
    """One zone, ~10 nodes that stay long enough to earn something, at the REAL 0.60 floor.

    The floor is the point of this run, so unlike the quick demo it is not lowered to the prior.
    A newcomer genuinely cannot be given safety-critical work, and watching it become able to is
    the thing being shown.
    """
    cfg = SimConfig()
    return replace(
        cfg,
        horizon_s=180.0,
        seed=7,
        churn=replace(cfg.churn, target_population=10, n_static_nodes=1,
                      attacker_fraction=0.25, churn_rate=1.0 / 120.0),
        tasks=replace(cfg.tasks, n_vehicles=8, arrival_rate_per_vehicle=3.0),
        attack=replace(cfg.attack, lies_about_resources=True,
                       queue_lie_fraction=1.0 - dishonesty,
                       capability_lie_aggression=0.9 * dishonesty),
    ).with_zones(n_zones=1, move_probability=0.0, trust_mode="shared")


def quick_world(dishonesty: float) -> SimConfig:
    """The original 30-second run. Too short for anyone to climb, so the floor is dropped to the
    prior - otherwise every task would fall back on the car and the demo would show the system
    refusing to work rather than working. Kept because it is watchable in half a minute."""
    cfg = SimConfig()
    cfg = replace(
        cfg,
        horizon_s=30.0,
        seed=7,
        churn=replace(cfg.churn, target_population=6, n_static_nodes=1,
                      attacker_fraction=0.34, churn_rate=0.08),
        tasks=replace(cfg.tasks, n_vehicles=2, arrival_rate_per_vehicle=0.8),
        attack=replace(cfg.attack, lies_about_resources=True,
                       queue_lie_fraction=1.0 - dishonesty,
                       capability_lie_aggression=0.9 * dishonesty),
    )
    return cfg.with_sc_floor(cfg.trust.prior).with_zones(
        n_zones=1, move_probability=0.0, trust_mode="shared")


class Narrator:
    """Turns raw simulation events into lines a person can read.

    Follows one node in full and summarises the rest. Without that filter a 180-second run at 24
    tasks/second prints some four thousand lines, which is not a demo.
    """

    def __init__(self, cfg: SimConfig, delay: float = 0.0, quick: bool = False) -> None:
        self.cfg = cfg
        self.delay = delay
        self.quick = quick
        self.floors = {k: s.trust_floor for k, s in cfg.tasks.classes.items()}
        self.follow: Optional[str] = None
        self.followed_tasks = 0
        self.assigned: Dict[str, str] = {}
        self.promoted: List[dict] = []
        self.isolated: List[dict] = []
        self.joined: Dict[str, bool] = {}
        self.first_critical_after_promotion: set = set()

    # -- plumbing ------------------------------------------------------------------

    def __call__(self, event: str, **fields) -> None:
        line = getattr(self, f"_{event}", lambda **_: None)(**fields)
        for text in ([line] if isinstance(line, str) else (line or [])):
            print(text, flush=True)
        if line and self.delay:
            import time
            time.sleep(self.delay)

    def eligible_for(self, trust: float) -> str:
        names = [k.value.replace("_", "-") for k, f in self.floors.items() if trust >= f]
        return ", ".join(names) if names else "nothing"

    # -- population ----------------------------------------------------------------

    def _join(self, now, zone, node, returning, **_):
        self.joined[node.node_id] = node.is_malicious
        who = "ATTACKER" if node.is_malicious else "honest"
        kind = "edge server" if node.static else "fog node"
        lines = [f"{now:7.2f}s  + {node.node_id} joins   {kind:<11} "
                 f"{node.cpu_ghz:.1f} GHz, {node.link_latency_s * 1000:4.1f} ms link  [{who}]"]
        if self.quick:
            return lines
        prior = self.cfg.trust.prior
        lines.append(f"{'':9}  starts at trust {prior:.2f}  ->  may be given: "
                     f"{self.eligible_for(prior)}")
        # Follow the first honest fog node that turns up once the run has settled.
        if self.follow is None and not node.is_malicious and not node.static and now > 1.0:
            self.follow = node.node_id
            lines.append(f"{'':9}  >>> following this one <<<")
        return lines

    def _leave(self, now, node, zone, **_):
        if node.node_id == self.follow:
            self.follow = None
            return (f"{now:7.2f}s  - {node.node_id} drives away  "
                    f"(was being followed; {self.followed_tasks} tasks seen)")
        return f"{now:7.2f}s  - {node.node_id} drives away" if self.quick else None

    # -- the moment that matters ---------------------------------------------------

    def _promote(self, now, node_id, trust, evidence, since_arrival, malicious, **_):
        self.joined.setdefault(node_id, malicious)
        self.promoted.append({"node_id": node_id, "at": now, "trust": trust,
                              "since": since_arrival, "malicious": malicious})
        tag = "  [ATTACKER - it behaved long enough to earn this]" if malicious else ""
        return [
            "",
            f"{now:7.2f}s  ** {node_id} CLEARS THE SAFETY-CRITICAL BAR **{tag}",
            f"{'':9}  trust {trust:.3f} >= {self.floors[Criticality.SAFETY_CRITICAL]:.2f}, "
            f"on {evidence} pieces of evidence it did not write, "
            f"{since_arrival:.1f}s after arriving",
            f"{'':9}  it may now be given: {self.eligible_for(trust)}",
            "",
        ]

    def _isolated(self, now, node_id, since_attack, trust, **_):
        self.isolated.append({"node_id": node_id, "at": now, "trust": trust})
        return (f"{now:7.2f}s  !! {node_id} FALLS BELOW THE BAR (trust {trust:.2f}) "
                f"- {since_attack:.1f}s after its first attack")

    # -- scheduling ----------------------------------------------------------------

    def _task(self, now, task, n_candidates, n_eligible, **_):
        if not self.quick:
            return None
        if not task.is_safety_critical:
            return None
        return (f"{now:7.2f}s  TASK {task.task_id}  {CLASS_TAG[task.criticality]}  "
                f"deadline {task.deadline_s * 1000:.0f} ms   "
                f"{n_eligible}/{n_candidates} candidates eligible")

    def _assign(self, now, task, node, claimed_s, trust, behaviour, **_):
        self.assigned[task.task_id] = node.node_id
        self.joined.setdefault(node.node_id, node.is_malicious)
        critical = task.is_safety_critical
        if self.quick:
            if not critical:
                return None
            tag = "ATTACKER" if node.is_malicious else "honest"
            score = "no record" if trust is None else f"trust {trust.weighted(
                self.cfg.tasks.classes[task.criticality].trust_weights):.2f}"
            plan = "   <- it has already decided to drop this" if behaviour.drop else ""
            return (f"{'':9}  -> {node.node_id}  claims {claimed_s * 1000:5.1f} ms, "
                    f"{score}  [{tag}]{plan}")

        if self.follow is None or node.node_id != self.follow:
            # Everyone else: only announce the first critical task a promoted node earns.
            if critical and node.node_id in {p["node_id"] for p in self.promoted} \
                    and node.node_id not in self.first_critical_after_promotion:
                self.first_critical_after_promotion.add(node.node_id)
                return (f"{now:7.2f}s  SAFETY -> {node.node_id}   "
                        f"<- first critical task it has earned")
            return None

        self.followed_tasks += 1
        weights = self.cfg.tasks.classes[task.criticality].trust_weights
        score = self.cfg.trust.prior if trust is None else trust.weighted(weights)
        why = ""
        if task.criticality is Criticality.BEST_EFFORT:
            why = "   (probation reserves cheap work for the least-known node)"
        if critical:
            why = "   <- EARNED: it could not have been given this before it had the evidence"
        return (f"{now:7.2f}s  {CLASS_TAG[task.criticality]} -> {node.node_id}  "
                f"trust {score:.3f}{why}")

    def _onboard(self, now, task, no_eligible, **_):
        if self.quick and task.is_safety_critical:
            why = "nothing was eligible" if no_eligible else "the policy chose to"
            return f"{'':9}  -> runs on the car itself ({why}) - slow, usually misses"
        return None

    def _settle(self, now, task, outcome, response_s, node_id, malicious, local, **_):
        if self.quick:
            if not task.is_safety_critical:
                return None
            mark, meaning = OUTCOME_MARK[outcome]
            took = f"{response_s * 1000:6.1f} ms" if response_s else "     -   "
            where = "car" if local else (node_id or "?")
            return f"{now:7.2f}s     {mark} {task.task_id} on {where}  {took}   {meaning}"
        if self.follow is None or node_id != self.follow:
            return None
        mark, meaning = OUTCOME_MARK[outcome]
        took = f"{response_s * 1000:6.1f} ms" if response_s else "    -    "
        return f"{'':9}     {mark} {took}   {meaning}  -> one more piece of evidence"


def summary(narrator: Narrator, result, cfg: SimConfig) -> None:
    sc = result.per_class[Criticality.SAFETY_CRITICAL]
    print("=" * 96)
    honest_promos = [p for p in narrator.promoted if not p["malicious"]]
    attacker_promos = [p for p in narrator.promoted if p["malicious"]]
    honest_joined = sum(1 for m in narrator.joined.values() if not m)
    attackers_joined = sum(1 for m in narrator.joined.values() if m)

    print("  Who earned the right to do safety-critical work?")
    print("  (the same test the scheduler applies: trust over the floor AND no violation record)")
    print(f"    honest nodes     {len(honest_promos):>3} of {honest_joined:<3} cleared "
          f"{cfg.tasks.classes[Criticality.SAFETY_CRITICAL].trust_floor:.2f}", end="")
    if honest_promos:
        print(f"   median wait {statistics.median(p['since'] for p in honest_promos):.1f}s")
    else:
        print()
    print(f"    attackers        {len(attacker_promos):>3} of {attackers_joined:<3} cleared it"
          f"        {len(narrator.isolated)} were pushed back below")
    print()
    print(f"  {sc.generated} safety-critical tasks: {sc.completed} on time, {sc.late} late, "
          f"{sc.dropped + sc.orphaned} never returned, {sc.local_fallback} ran on the car")
    print(f"  {result.safety_critical_exposure:.1%} of them reached an attacker "
          f"(attackers were {result.malicious_node_fraction:.0%} of the live population)")
    print("=" * 96)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="trust_threshold",
                        choices=["round_robin", "mct", "mobility_aware", "trust_threshold"])
    parser.add_argument("--delay", type=float, default=0.0,
                        help="seconds to pause between lines, for a live audience")
    parser.add_argument("--dishonesty", type=float, default=1.0)
    parser.add_argument("--eligibility", default="threshold", choices=["threshold", "lcb"],
                        help="lcb discounts a node by how little is known about it, so the bar "
                             "takes real evidence to clear rather than a good early streak")
    parser.add_argument("--quick", action="store_true",
                        help="the original 30s run: safety-critical only, floor at the prior")
    args = parser.parse_args()

    cfg = quick_world(args.dishonesty) if args.quick else onramp_world(args.dishonesty)
    if args.eligibility != "threshold":
        cfg = cfg.with_eligibility(args.eligibility)
    if args.policy != "trust_threshold":
        cfg = cfg.no_trust()

    floors = cfg.tasks.classes
    print()
    print("=" * 96)
    if args.quick:
        print(f"  Live run (quick)  -  scheduler: {args.policy}   "
              f"1 zone, {cfg.churn.target_population} nodes, {cfg.tasks.n_vehicles} vehicles")
    else:
        print("  VeriSched-VEC live  -  earning the right to do safety-critical work")
        print(f"  1 zone, ~{cfg.churn.target_population} mobile nodes + "
              f"{cfg.churn.n_static_nodes} edge server, {cfg.tasks.n_vehicles} vehicles, "
              f"{cfg.horizon_s:.0f}s, scheduler: {args.policy}")
    print(f"  {cfg.churn.attacker_fraction:.0%} of arriving nodes are attackers. They advertise "
          f"well, then drop safety-critical work.")
    if args.policy == "trust_threshold":
        print()
        print(f"  Every node starts at trust {cfg.trust.prior:.2f}. The bars it has to clear:")
        for k in (Criticality.BEST_EFFORT, Criticality.EFFICIENCY, Criticality.SAFETY_CRITICAL):
            note = {Criticality.BEST_EFFORT: "anyone, including a total stranger",
                    Criticality.EFFICIENCY: "anyone sitting at the prior",
                    Criticality.SAFETY_CRITICAL: "must be EARNED"}[k]
            print(f"      {k.value.replace('_', '-'):<16} {floors[k].trust_floor:.2f}   <- {note}")
    if args.quick:
        print("  Showing safety-critical tasks only.")
    print("=" * 96)

    narrator = Narrator(cfg, delay=args.delay, quick=args.quick)
    result = Simulation(cfg, policy_name=args.policy, tracer=narrator).run()
    summary(narrator, result, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
