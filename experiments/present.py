"""The presentation demo: the whole project in seven steps, paced for talking over.

Press Enter to move to the next step. Each step prints a short explanation, runs something real,
and shows its result. Nothing here is pre-recorded except step 6, which reads the saved results of
the final evaluation (it took three hours to produce, so it is not re-run live).

  1  The world          what is being simulated
  2  The problem        a scheduler that believes what nodes say picks the liars
  3  The evidence       what the blockchain records, and how liars' scores collapse
  4  Earning trust      one new node, followed live, from stranger to trusted
  5  Head to head       every scheduler on the same roads, including the trained AI
  6  The evaluation     the final results on real traffic, with confidence intervals
  7  Honest limits      what does not work yet

Run:  python -u -m experiments.present            # pauses between steps
      python -u -m experiments.present --auto     # runs straight through (~1 minute)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

from verisched.config import SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.env import Simulation
from verisched.traces import LUST_TEST, LUST_TRACE

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "checkpoints" / "gat_mappo_lust.pt"
"""Trained on real LuST traffic (experiments/train_demo_lust.py)."""
RESULTS = ROOT / "results" / "phase14_steady.jsonl"
"""The final evaluation on real traffic, split into cold start and steady state (phase14_steady.py)."""
SC = Criticality.SAFETY_CRITICAL
WIDTH = 92
AUTO = False


def banner(n: int, title: str, lines) -> None:
    print()
    print("=" * WIDTH)
    print(f"  STEP {n}  -  {title}")
    print("=" * WIDTH)
    for line in lines:
        print(f"  {line}")
    print()


def pause() -> None:
    if AUTO:
        return
    try:
        input("  [press Enter to continue] ")
    except EOFError:
        pass


def world(dishonesty: float = 1.0, horizon: float = 30.0, seed: int = 11) -> SimConfig:
    """Real Luxembourg traffic, 08:00-08:30 - roads the AI never trained on."""
    cfg = replace(SimConfig(), horizon_s=horizon, seed=seed).with_trace(LUST_TRACE, LUST_TEST)
    return replace(cfg, attack=replace(cfg.attack, queue_lie_fraction=1.0 - dishonesty,
                                       capability_lie_aggression=0.9 * dishonesty))


# -------------------------------------------------------------------------------- steps

def step_world() -> None:
    cfg = SimConfig()
    spec = cfg.tasks.classes
    banner(1, "The world we simulate", [
        "1.2 km of a real main road in Luxembourg, with 5 traffic lights, replayed from the",
        "SUMO traffic simulator at the 08:00 rush hour (the LuST scenario). It is split into",
        f"{cfg.zones.n_zones} zones; each has a roadside unit (RSU) running an AI agent.",
        "About 36 connected cars are on it at a time - they queue at lights, enter and leave.",
        f"Each asks for help with {cfg.tasks.arrival_rate_per_vehicle:.0f} jobs a second.",
        f"About {cfg.churn.target_population} helper nodes per zone come and go "
        f"(they stay ~{1 / cfg.churn.churn_rate:.0f} s). {cfg.churn.attacker_fraction:.0%} "
        f"of them are attackers.",
        "",
        "Three kinds of job:",
        f"   urgent (collision warning)   deadline {spec[SC].deadline_s * 1000:.0f} ms, "
        f"needs trust >= {spec[SC].trust_floor:.2f}",
        f"   efficiency (map update)      deadline "
        f"{spec[Criticality.EFFICIENCY].deadline_s * 1000:.0f} ms, needs trust >= "
        f"{spec[Criticality.EFFICIENCY].trust_floor:.2f}",
        f"   background                   deadline "
        f"{spec[Criticality.BEST_EFFORT].deadline_s * 1000:.0f} ms, anyone",
        "",
        f"The car's own computer needs ~43 ms for an urgent job - too slow for "
        f"{spec[SC].deadline_s * 1000:.0f} ms. It has to trust someone else.",
    ])


def step_problem() -> None:
    banner(2, "The problem: nodes describe themselves, and can lie", [
        "Attackers claim to be fast and idle. The obvious scheduler - 'pick whoever says they",
        "will finish first' - believes them. Running it now with no trust at all ...",
    ])
    result = Simulation(world().no_trust(), policy_name="mct").run()
    sc = result.per_class[SC]
    print(f"    urgent jobs sent to attackers : {result.safety_critical_exposure:6.1%}")
    print(f"    attackers in the population   : {SimConfig().churn.attacker_fraction:6.1%}")
    print(f"    urgent deadlines missed       : {sc.deadline_miss_rate:6.1%}")
    print()
    print("  It does not just fail to avoid liars - it SEEKS THEM OUT, because the number it")
    print("  compares is the one the liar wrote.")


def step_evidence() -> None:
    banner(3, "The fix, part 1: evidence nobody can fake alone", [
        "Every finished job produces a receipt, signed by the car AND by a roadside unit from a",
        "different company. The node being judged never signs its own verdict. Trust is built",
        "only from these receipts. Running the trust-aware scheduler ...",
    ])
    sim = Simulation(world(), policy_name="trust_threshold")
    result = sim.run()
    ledger = sim.ledgers[0]
    receipt = next(r for r in ledger.receipts if r.delivered)
    print(f"    one receipt:  task {receipt.task_id}, served by {receipt.node_id} "
          f"(company {receipt.subject_operator})")
    print(f"                  signed by {sorted(receipt.signers)} - not by the node itself")
    print(f"    receipts written: {len(ledger.receipts)}, bundled into "
          f"{result.ledger.writes_submitted} blockchain writes")
    spec = SimConfig().tasks.classes[SC]
    honest, liars = [], []
    for node_id, state in ledger.world.items():
        if state.evidence_count >= 5:
            v = state.read(sim.cfg.horizon_s)
            (liars if sim._was_malicious.get(node_id) else honest).append(
                (v.weighted(spec.trust_weights), v.values[TrustDim.HONESTY]))
    print()
    print(f"    honest nodes : trust {statistics.fmean(t for t, _ in honest):.2f}, "
          f"honesty score {statistics.fmean(h for _, h in honest):.2f}")
    print(f"    attackers    : trust {statistics.fmean(t for t, _ in liars):.2f}, "
          f"honesty score {statistics.fmean(h for _, h in liars):.2f}")
    print(f"    urgent jobs sent to attackers now: {result.safety_critical_exposure:.1%}")
    print()
    print("  'Honesty' = did you deliver as fast as YOU promised. That is what catches liars.")


def step_earning() -> None:
    banner(4, "The fix, part 2: strangers must earn critical work", [
        "Every node starts at 0.50 - allowed background and efficiency jobs, NOT urgent ones",
        "(those need 0.60). Following one new, honest node live ...",
    ])
    from experiments.live import Narrator, onramp_world

    class Short(Narrator):
        """Show the followed node's story, then stop printing."""

        def __init__(self, cfg):
            super().__init__(cfg)
            self.lines = 0
            self.done = False

        def __call__(self, event, **fields):
            if self.done:
                return
            if event == "promote" and fields.get("node_id") != self.follow:
                return
            if event == "assign" and self.follow is not None \
                    and fields["node"].node_id == self.follow and fields["task"].is_safety_critical:
                print(f"{fields['now']:7.2f}s  URGENT job -> {self.follow}   <- its first "
                      f"critical task, earned")
                self.done = True
                return
            if self.lines > 22:
                return
            before = self.follow
            line = getattr(self, f"_{event}", lambda **_: None)(**fields)
            if line and (event in ("join", "promote") and (self.follow or before)):
                if event == "join" and fields["node"].node_id != self.follow:
                    return
                for text in ([line] if isinstance(line, str) else line):
                    print(text)
                    self.lines += 1
            elif line and event in ("assign", "settle"):
                for text in ([line] if isinstance(line, str) else line):
                    print(text)
                    self.lines += 1

    cfg = replace(onramp_world(1.0), horizon_s=60.0)
    Simulation(cfg, policy_name="trust_threshold", tracer=Short(cfg)).run()
    print()
    print("  It earned its place on cheap jobs, by evidence it could not write itself.")


def step_head_to_head() -> None:
    banner(5, "Head to head: every scheduler on the same roads", [
        "Same cars, same nodes, same attackers - only the scheduler changes. The AI is the",
        "trained graph-attention + multi-agent PPO model. Running (this takes a minute) ...",
    ])
    policies = [("round robin", "round_robin", True), ("fastest claim", "mct", True),
                ("trust threshold (best rule)", "trust_threshold", False)]
    net = None
    if CHECKPOINT.exists():
        from verisched.learning.checkpoint import CheckpointMismatch, load_checkpoint
        from verisched.learning.model import SchedulerNet
        try:
            net, _ = load_checkpoint(CHECKPOINT, SchedulerNet())
        except CheckpointMismatch as exc:
            print(f"  (AI row skipped: {exc})")
    print(f"    {'scheduler':<30}{'urgent jobs to attackers':>26}{'urgent deadlines missed':>26}")
    for label, name, no_trust in policies + ([("GAT + MAPPO (AI)", "ai", False)] if net else []):
        exp, miss = [], []
        for seed in (21, 22):
            cfg = world(horizon=30.0, seed=seed)
            if no_trust:
                cfg = cfg.no_trust()
            if name == "ai":
                from verisched.learning.policy import LearnedPolicy
                sim = Simulation(cfg, policy=LearnedPolicy(cfg, net=net, train=False,
                                                           stochastic=True))
            else:
                sim = Simulation(cfg, policy_name=name)
            r = sim.run()
            exp.append(r.safety_critical_exposure)
            miss.append(r.per_class[SC].deadline_miss_rate)
        print(f"    {label:<30}{statistics.fmean(exp):>26.1%}{statistics.fmean(miss):>26.1%}")
    print()
    print("  (Two short runs, for illustration. The real numbers are in the next step.)")


def step_evaluation() -> None:
    banner(6, "The evaluation: real traffic, 18 trained models, unseen test roads", [
        "AI models trained on 07:30-08:00 Luxembourg traffic; tested on 5-minute runs of 08:00-08:30",
        "traffic they never saw. Shown: STEADY STATE, after the first minute. (In the first",
        "minute every helper is a stranger; that start-up is reported separately.)",
    ])
    if not RESULTS.exists():
        print("  (results file not found - see docs/presentation/statistics.md)")
        return
    rows = [json.loads(line) for line in RESULTS.open()]

    def mean(row, attack, key):
        return statistics.fmean(r["steady_" + key] for r in rows if r["row"] == row and r["attack"] == attack)

    attacks = ("obvious", "subtle", "camouflaged", "careful")
    print(f"    {'':<30}" + "".join(f"{a:>13}" for a in attacks))
    for key, name in (("sc_exposure", "urgent jobs to attackers"),
                      ("sc_miss", "urgent deadlines missed")):
        print(f"    {name}")
        for row, label in (("3b trust-threshold", "best rule"), ("8 GAT+MAPPO", "AI (with trust)"),
                           ("6b no trust anywhere", "AI without trust")):
            print(f"      {label:<28}" + "".join(f"{mean(row, a, key):>13.1%}" for a in attacks))
    print()
    print("  Against subtle, camouflaged and careful attackers the AI is safer than the best rule")
    print("  and misses fewer deadlines. Taking trust away lets more urgent jobs reach those")
    print("  attackers - twice as many camouflaged ones - at no real cost in deadlines once running.")


def step_limits() -> None:
    banner(7, "Honest limits - what does not work yet", [
        "1. Against obvious liars the best rule is slightly safer on urgent work (0.00% vs 0.25%),",
        "   though it misses 47% of all jobs.",
        "2. The first minute is hard: while every helper is a stranger, trust costs 3-6 points of",
        "   urgent misses as jobs wait on the car.",
        "3. No single part of the AI (graph network, 4 trust scores, migration) has been shown to",
        "   matter on its own; the system as a whole does.",
        "4. The ledger runs for real on Hyperledger Fabric, end to end; the big experiments use",
        "   its simulation for speed (the two compute identical trust), and real runs are short.",
    ])


def main() -> int:
    global AUTO
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true", help="run without pausing")
    args = parser.parse_args()
    AUTO = args.auto

    print()
    print("#" * WIDTH)
    print("  VeriSched-VEC  -  trust-aware task scheduling for self-driving cars")
    print("  Blockchain-attested trust + graph attention + multi-agent reinforcement learning")
    print("#" * WIDTH)
    pause()
    for step in (step_world, step_problem, step_evidence, step_earning, step_head_to_head,
                 step_evaluation, step_limits):
        step()
        pause()
    print()
    print("  End of demo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
