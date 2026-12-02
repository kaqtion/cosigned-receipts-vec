"""Churn process tests: does the population behave like the M/M/inf system it claims to be?"""

from __future__ import annotations

import random
import statistics
from dataclasses import replace

from verisched.config import SimConfig
from verisched.churn import NodePopulation


def _run(cfg: SimConfig, seed: int = 0):
    pop = NodePopulation(cfg, random.Random(seed))
    pop.seed_initial(0.0)
    now, dt = 0.0, cfg.step_dt
    while now < cfg.horizon_s:
        pop.step(now, dt)
        now += dt
    return pop


def test_steady_state_population_matches_lambda_over_mu():
    cfg = SimConfig()
    expected = cfg.churn.target_population + cfg.churn.n_static_nodes
    assert abs(_mean_population(cfg.churn.churn_rate) - expected) / expected < 0.12


def _mean_population(churn_rate: float, dwells: float = 20.0, seeds: int = 5) -> float:
    """Average population over a horizon measured in mean dwell times.

    The horizon has to scale with the dwell time. Seeding the pool at exactly the target and
    running for two dwells measures a start-up transient, not the steady state — the process
    needs several relaxation times to mix, and at churn 0.01 one dwell is already 100 s.
    """
    base = SimConfig()
    cfg = base.with_churn(churn_rate)
    horizon = dwells / churn_rate
    means = []
    for seed in range(seeds):
        means.append(_run(replace(cfg, horizon_s=horizon), seed).mean_population)
    return statistics.fmean(means)


def test_higher_churn_rate_does_not_change_mean_population():
    """Churn rate is turnover, not size. If raising it shrank the pool, every churn sweep
    would be confounded by capacity rather than isolating turnover."""
    expected = SimConfig().churn.target_population + SimConfig().churn.n_static_nodes
    for churn_rate in (0.01, 0.05, 0.20):
        mean = _mean_population(churn_rate)
        assert abs(mean - expected) / expected < 0.12, (
            f"churn {churn_rate}: mean population {mean:.1f} vs expected {expected}"
        )


def test_higher_churn_rate_increases_turnover():
    base = SimConfig(horizon_s=200.0)
    slow = _run(base.with_churn(0.01))
    fast = _run(base.with_churn(0.20))
    assert fast.arrivals > slow.arrivals * 5


def test_dwell_times_are_exponential_with_the_configured_mean():
    cfg = SimConfig(horizon_s=400.0)
    pop = NodePopulation(cfg, random.Random(0))
    pop.seed_initial(0.0)
    dwells = [n.departure_time - n.arrival_time for n in pop.active.values() if not n.static]
    for _ in range(300):
        for node in pop._spawn(0.0, static=False),:
            dwells.append(node.departure_time - node.arrival_time)
    assert abs(statistics.fmean(dwells) - cfg.churn.mean_dwell_s) / cfg.churn.mean_dwell_s < 0.2


def test_static_nodes_never_depart():
    """RSU-attached servers are infrastructure. If they churned, there would be no stable
    honest option and the comparison would be measuring something else."""
    pop = _run(SimConfig(horizon_s=200.0))
    static = [n for n in pop.active.values() if n.static]
    assert len(static) == SimConfig().churn.n_static_nodes


def test_attacker_fraction_is_respected():
    cfg = replace(SimConfig(horizon_s=200.0), churn=replace(SimConfig().churn, attacker_fraction=0.3))
    pop = _run(cfg)
    malicious = sum(1 for n in pop.active.values() if n.is_malicious)
    fraction = malicious / len(pop.active)
    assert 0.15 < fraction < 0.45, f"attacker fraction {fraction:.2f} far from configured 0.30"


def test_static_nodes_are_never_malicious():
    pop = _run(SimConfig(horizon_s=100.0))
    assert not any(n.is_malicious for n in pop.active.values() if n.static)
