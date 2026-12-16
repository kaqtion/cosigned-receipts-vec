"""Capture real epoch payloads for the Fabric epoch benchmark (docs/review-dec-checks.md, "Runs of 4 Dec").

Runs one simulation with the Fabric ledger backend against the bridge in mock mode, which writes every
epoch it receives to the CAPTURE file. Nothing is written to results/; this is not an experiment, only
the input for fabric/bench/epoch_bench.js. On Windows (Git Bash):

    MOCK=1 CAPTURE=fabric/bench/epochs.jsonl node fabric/bridge/server.js &
    python -u -m experiments.capture_epochs
    kill %1

The run is paced to the wall clock like experiments/fabric_eval.py (120 s of simulated traffic, about two
minutes), with the threshold-rule scheduler, which needs no trained network.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from experiments.fabric_eval import world
from verisched.env import Simulation
from verisched.traces import LUST_TEST


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", default="camouflaged")
    parser.add_argument("--seed", type=int, default=87011)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--url", default="http://127.0.0.1:7700")
    args = parser.parse_args()
    cfg = replace(world(args.attack, True, LUST_TEST).with_seed(args.seed), horizon_s=args.horizon)
    cfg = replace(cfg, ledger=replace(cfg.ledger, backend="fabric", fabric_url=args.url, fabric_time_scale=1.0))
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    stats = sim.ledgers[0].close()
    print(f"captured: {stats.get('epochs')} epochs, {stats.get('records')} records, {stats.get('failures')} failures")


if __name__ == "__main__":
    main()
