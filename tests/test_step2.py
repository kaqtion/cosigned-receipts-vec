"""Step 2 additions: mixed attacker types, the on-off advert, and the learning-curve hook."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace

from experiments.step2 import SEVEN, TRAIN_MIX, TYPES, with_attack
from verisched.attackers import make_profile
from verisched.churn import NodePopulation
from verisched.config import AttackConfig, SimConfig
from verisched.enums import Criticality
from verisched.records import ResourceCommitment


def _attackers(cfg: SimConfig, seed: int = 0):
    pop = NodePopulation(cfg, random.Random(seed))
    pop.seed_initial(0.0)
    return [n for n in pop.active.values() if n.is_malicious]


def test_a_mix_gives_each_attacker_one_of_its_types():
    cfg = replace(with_attack(SimConfig(), "all"), churn=replace(SimConfig().churn, target_population=400))
    kinds = Counter(n.profile.cfg for n in _attackers(cfg))
    assert len(kinds) == len(SEVEN)
    assert all(k.mix == () for k in kinds)


def test_no_mix_keeps_the_old_random_stream():
    cfg = SimConfig()
    before = [(n.node_id, n.cpu_ghz) for n in _attackers(cfg)]
    after = [(n.node_id, n.cpu_ghz) for n in _attackers(replace(cfg, attack=replace(cfg.attack, mix=())))]
    assert before == after


def test_types_do_not_inherit_from_one_another():
    base = with_attack(SimConfig(), "camouflaged")
    careful = with_attack(base, "careful").attack
    assert not careful.lies_about_resources and not careful.camouflage
    manip = with_attack(base, "manipulation").attack
    assert manip.drop_prob == 0.0 and manip.corrupt_prob == 0.5
    assert set(TRAIN_MIX) <= set(TYPES)


def test_on_off_is_honest_in_both_channels_in_the_off_phase():
    cfg = with_attack(SimConfig(), "on-off").attack
    profile = make_profile(cfg, malicious=True)
    honest = ResourceCommitment(node_id="n", committed_at=0.0, cpu_ghz=2.0, queue_delay_s=0.5, link_latency_s=0.02,
                                bandwidth_mbps=20.0, memory_free_mb=1024.0, energy_fraction=0.5)
    on, off = 0.25 * cfg.duty_cycle_s, 0.75 * cfg.duty_cycle_s
    assert not profile.advertise(honest, on).truthful
    assert profile.advertise(honest, off) == honest
    rng = random.Random(0)
    assert not any(profile.behaviour(Criticality.SAFETY_CRITICAL, off, rng).is_attack for _ in range(50))
    assert any(profile.behaviour(Criticality.SAFETY_CRITICAL, on, rng).is_attack for _ in range(50))


def test_training_reports_every_iteration():
    from verisched.learning.train import PPOConfig, train
    rows = []
    cfg = replace(with_attack(SimConfig(), "mix"), horizon_s=5.0)
    train(cfg, PPOConfig(iterations=2), log=lambda *a: None,
          on_iteration=lambda i, net, row: rows.append(row))
    assert [r["iteration"] for r in rows] == [0, 1]
    assert {"reward", "sc_exposure", "sc_miss", "entropy"} <= set(rows[0])


def test_selective_attackers_pick_their_targets():
    from verisched.attackers import targets_car
    spare_own = with_attack(SimConfig(), "selective").attack
    hit = [op for op in range(6) if targets_car(spare_own, "op02", f"op{op:02d}", 0.0, 6)]
    assert hit == [0, 1, 3, 4, 5]
    one = with_attack(SimConfig(), "selective-one").attack
    assert [op for op in range(6) if targets_car(one, "op02", f"op{op:02d}", 0.0, 6)] == [3]
    move = with_attack(SimConfig(), "selective-move").attack
    before = [op for op in range(6) if targets_car(move, "op02", f"op{op:02d}", 149.0, 6)]
    after = [op for op in range(6) if targets_car(move, "op02", f"op{op:02d}", 150.0, 6)]
    assert before == [3] and after == [4]
    assert targets_car(with_attack(SimConfig(), "careful").attack, "op02", "op02", 0.0, 6)


def test_per_operator_trust_keeps_each_operators_evidence_apart():
    from verisched.env import Simulation
    from verisched.ledger import OperatorLedgers
    cfg = replace(with_attack(SimConfig(), "selective-one"), horizon_s=30.0).with_trust_mode("operator")
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    store = sim.zones[0].ledger
    assert isinstance(store, OperatorLedgers) and all(z.ledger is store for z in sim.zones)
    counts = {}
    for op, ledger in store.by_operator.items():
        for nid, st in ledger.world.items():
            view = st.read(30.0)
            counts.setdefault(nid, []).append(view.evidence_count)
    # Some helper served cars of several operators, and its stores do not hold the same evidence.
    assert any(len(set(c)) > 1 for c in counts.values())
    # A selective attacker is only a threat to the cars it targets: some jobs land on one that
    # serves that car honestly, and no job counts as targeted without landing on an attacker.
    assert any(r[3] and not r[7] for r in sim.task_log)
    assert all(r[3] or not r[7] for r in sim.task_log)


def _witness_run(attestation: str, horizon: float = 40.0, unsigned: str = "drop", sim_out=None):
    from experiments.step2 import colluding
    from verisched.env import Simulation
    cfg = colluding(SimConfig(), attestation)
    cfg = replace(cfg, horizon_s=horizon, disputes=replace(cfg.disputes, unsigned=unsigned))
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    if sim_out is not None:
        sim_out.append(sim)
    return sim.witness


def test_the_attestation_rule_decides_whether_a_colluding_operator_fakes_get_through():
    remote, local, off = (_witness_run(m) for m in ("remote", "local", "off"))
    # As built, a remote peer co-signs what it is sent, so fakes pass in the colluder's own area.
    assert remote["unsigned"] == 0 and remote["fakes_passed"] > 0
    # Requiring an independent local witness stops every fake, at the price of unsigned receipts.
    assert local["fakes_passed"] == 0 and local["unsigned"] > 0
    # Switched off, the colluder's own RSU co-signs; nothing goes unsigned.
    assert off["unsigned"] == 0 and off["fakes_passed"] > 0
    # Elsewhere an honest local RSU saw no result and files the truth, when co-signing is on. With it off
    # (the Beta baseline) the RSU files nothing and the car's word stands (env.py, fixed 26 Nov 2026).
    assert remote["fakes_blocked"] > 0 and off["fakes_blocked"] == 0


def test_fake_cars_inflate_an_attackers_record_unless_capped():
    from verisched.env import Simulation

    def urgent_trust(cap: int, sybil: str) -> float:
        cfg = replace(with_attack(SimConfig(), sybil), horizon_s=30.0)
        cfg = replace(cfg, disputes=replace(cfg.disputes, pair_evidence_cap=cap))
        sim = Simulation(cfg, policy_name="trust_threshold")
        sim.run()
        ledger = sim.zones[0].ledger
        views = [ledger.read_own_trust(n) for n, bad in sim._was_malicious.items() if bad]
        w = cfg.tasks.classes[Criticality.SAFETY_CRITICAL].trust_weights
        return sum(v.weighted(w) for v in views if v) / max(1, len(views))

    plain, stuffed, capped = urgent_trust(0, "careful"), urgent_trust(0, "sybil"), urgent_trust(1, "sybil")
    assert stuffed > plain + 0.05
    assert capped < stuffed


def test_self_reports_flatter_attackers():
    from verisched.env import Simulation

    def attacker_trust(self_reports: bool) -> float:
        cfg = replace(with_attack(SimConfig(), "careful"), horizon_s=30.0)
        cfg = replace(cfg, trust=replace(cfg.trust, self_reports=self_reports))
        sim = Simulation(cfg, policy_name="trust_threshold")
        sim.run()
        w = cfg.tasks.classes[Criticality.SAFETY_CRITICAL].trust_weights
        views = [sim.zones[0].ledger.read_own_trust(n) for n, bad in sim._was_malicious.items() if bad]
        return sum(v.weighted(w) for v in views if v) / max(1, len(views))

    assert attacker_trust(True) > attacker_trust(False)


def test_returning_helpers_bring_their_record_and_behaviour():
    from experiments.step2 import Step2Simulation, previous_session, with_returning
    cfg = replace(with_attack(SimConfig(), "careful"), horizon_s=20.0)
    pool = previous_session(cfg, length=20.0)
    by_id = {p.node_id: p for p in pool}
    assert pool and all(p.node_id.startswith("ret-") for p in pool)
    cfg = replace(cfg, churn=replace(cfg.churn, returning_share=0.5))
    sim = with_returning(Step2Simulation(cfg, policy_name="trust_threshold"), pool)
    sim.run()
    back = [n for n in sim._was_malicious if n.startswith("ret-")]
    assert 0.3 < len(back) / len(sim._was_malicious) < 0.7
    for nid in back:
        assert sim._was_malicious[nid] == by_id[nid].is_malicious
    earned = [by_id[n].carried[""].evidence_count for n in back if by_id[n].carried]
    now = [sim.zones[0].ledger.read_own_trust(n).evidence_count for n in back if by_id[n].carried]
    assert sum(earned) > 0 and all(b >= a for a, b in zip(earned, now))


def test_no_returning_share_draws_nothing():
    from experiments.step2 import Step2Simulation, previous_session, with_returning
    cfg = replace(with_attack(SimConfig(), "careful"), horizon_s=10.0)
    plain = Step2Simulation(cfg, policy_name="trust_threshold")
    plain.run()
    pooled = with_returning(Step2Simulation(cfg, policy_name="trust_threshold"),
                            previous_session(cfg, length=10.0))
    pooled.run()
    assert plain.task_log == pooled.task_log


def test_unsigned_receipts_score_only_bad_news():
    from verisched.enums import TrustDim
    sims: list = []
    drop = _witness_run("local", sim_out=sims)
    fail = _witness_run("local", unsigned="failures", sim_out=sims)
    # Same receipts go unsigned; with the fallback some of them now count, and still no fake does.
    assert fail["unsigned"] > 0 and fail["unsigned_scored"] > 0 and drop["unsigned_scored"] == 0
    assert fail["fakes_passed"] == 0 and fail["fakes_unsigned"] > 0
    # Bad news only: no attacker ends up better off than without the fallback.
    def avail(sim):
        out = {}
        for z in sim.zones:
            for nid, bad in sim._was_malicious.items():
                v = z.ledger.read_own_trust(nid)
                if bad and v is not None:
                    out[nid] = v.values[TrustDim.AVAILABILITY]
        return out
    a, b = avail(sims[0]), avail(sims[1])
    common = set(a) & set(b)
    assert common and sum(b[n] for n in common) <= sum(a[n] for n in common)


def test_beta_reputation_is_the_forgotten_mean_of_ratings():
    from verisched.config import TrustConfig
    from verisched.enums import TrustDim
    from verisched.trust import TrustState
    cfg = TrustConfig(model="beta")
    st = TrustState("n", "op00", cfg, now=0.0)
    assert abs(st.read(0.0).values[TrustDim.AVAILABILITY] - 0.5) < 1e-12
    for _ in range(3):
        st.observe(TrustDim.AVAILABILITY, 1.0, now=0.0)
    st.observe(TrustDim.AVAILABILITY, 0.0, now=0.0)
    # r = 3, s = 1: (3 + 2 * 0.5) / (4 + 2)
    assert abs(st.read(0.0).values[TrustDim.AVAILABILITY] - 4.0 / 6.0) < 1e-12
    # Forgetting pulls it back toward the prior, never past it.
    later = st.read(1000.0).values[TrustDim.AVAILABILITY]
    assert 0.5 < later < 4.0 / 6.0


def test_beta_baseline_is_fooled_by_a_colluding_operator():
    from experiments.step2 import beta, colluding
    from verisched.env import Simulation
    cfg = beta(colluding(SimConfig(), "local"))
    sim = Simulation(replace(cfg, horizon_s=40.0), policy_name="trust_threshold")
    sim.run()
    # No co-signing: nothing goes unsigned, and the colluder's fakes are scored as successes.
    assert sim.witness["unsigned"] == 0 and sim.witness["fakes_passed"] > 0


def test_rule_margin_reaches_the_policy():
    from verisched.baselines import make_policy
    assert make_policy("trust_threshold", replace(SimConfig(), rule_margin=0.25)).margin == 0.25
    assert make_policy("trust_threshold", SimConfig()).margin == 0.1


def test_a_rejoined_attacker_is_honest_for_a_while():
    from experiments.step2 import with_attack
    from verisched.env import Simulation
    cfg = replace(with_attack(SimConfig(), "rejoin"), horizon_s=60.0)
    assert cfg.attack.whitewash and cfg.attack.rejoin_honest_s == 30.0
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    rejoined = [n for z in sim.zones for n in z.pop.active.values() if n.rejoins]
    assert sim.metrics.whitewashes > 0 and rejoined
    node = rejoined[0]
    # Inside its honest period it advertises the truth; after it, the lie comes back.
    assert node.honest_until > 0.0
    assert node.advertise(node.honest_until - 1.0).truthful
    assert not node.advertise(node.honest_until + 1.0).truthful


def test_a_colluding_operator_frames_its_rivals():
    from experiments.step2 import with_attack
    from verisched.env import Simulation
    base = with_attack(SimConfig(), "careful")
    cfg = replace(base, horizon_s=40.0,
                  attack=replace(base.attack, attacker_operators=1, frame_rivals=True))
    sim = Simulation(cfg, policy_name="trust_threshold")
    sim.run()
    assert sim.witness["framed"] > 0
    quiet = Simulation(replace(cfg, attack=replace(cfg.attack, frame_rivals=False)),
                       policy_name="trust_threshold")
    quiet.run()
    assert quiet.witness["framed"] == 0


def test_per_rsu_networks_train_and_test_with_per_rsu_trust():
    from experiments.step2_main import base_world, setting_cfg
    from verisched.traces import LUST_TRAIN
    assert base_world("mix", "local", LUST_TRAIN).zones.trust_mode == "local"
    assert setting_cfg("default", "-", "careful", "local").zones.trust_mode == "local"
    assert base_world("mix", "proposed", LUST_TRAIN).zones.trust_mode == "shared"
