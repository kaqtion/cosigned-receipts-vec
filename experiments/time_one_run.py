"""Time one 300 s test run, split into simulation, feature encoding and network time (Step 2,
supervisor's compute question). Single process, one torch thread, as in the main run's workers.

Run:  python -u -m experiments.time_one_run
"""

from __future__ import annotations

import time
from dataclasses import replace

import torch

import verisched.learning.policy as policy_mod
from experiments.phase15_lust_all import EVAL_HORIZON, LEARNED, learned_policy
from experiments.step2 import Step2Simulation, world
from verisched.learning.model import SchedulerNet
from verisched.traces import LUST_TEST

SEED = 86011
NET = "checkpoints/lc_pilot/proposed_111000_120.pt"

clock = {"encode": 0.0, "network": 0.0, "decisions": 0}


def _timed(fn, key):
    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            clock[key] += time.perf_counter() - t
    return wrap


def main() -> None:
    torch.set_num_threads(1)
    _, encoder, placement, *_ = LEARNED[5]
    net = SchedulerNet(trust_placement=placement, encoder=encoder)
    net.load_state_dict(torch.load(NET, weights_only=False)["state_dict"])
    policy_mod.encode_decision = _timed(policy_mod.encode_decision, "encode")
    forward = net.forward

    def counted(*a, **k):
        clock["decisions"] += 1
        return forward(*a, **k)
    net.forward = _timed(counted, "network")

    cfg = replace(world("mix", LUST_TEST, True).with_seed(SEED), horizon_s=EVAL_HORIZON)
    t0 = time.perf_counter()
    sim = Step2Simulation(cfg, policy=learned_policy(cfg, net, SEED + 111000))
    built = time.perf_counter() - t0
    sim.run()
    total = time.perf_counter() - t0
    sim_only = total - clock["encode"] - clock["network"]
    print(f"  learned run, 300 s simulated, seed {SEED}: {total:.1f} s wall")
    print(f"    set-up (traces, world)  {built:6.1f} s")
    print(f"    simulation              {sim_only - built:6.1f} s ({(sim_only - built) / total:.0%})")
    print(f"    feature encoding        {clock['encode']:6.1f} s ({clock['encode'] / total:.0%})")
    print(f"    network forward passes  {clock['network']:6.1f} s ({clock['network'] / total:.0%}),"
          f" {clock['decisions']:,} decisions, {1000 * clock['network'] / max(1, clock['decisions']):.2f} ms each")

    t0 = time.perf_counter()
    cfg = replace(world("mix", LUST_TEST, True).with_seed(SEED), horizon_s=EVAL_HORIZON)
    Step2Simulation(cfg, policy_name="trust_threshold").run()
    print(f"  rule run (trust threshold), same seed: {time.perf_counter() - t0:.1f} s wall")


if __name__ == "__main__":
    main()
