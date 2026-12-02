"""RSU-issued probes (D-27) and class-segmented evidence (D-28)."""

from dataclasses import replace

import pytest

from verisched.config import SimConfig, TrustConfig
from verisched.enums import Criticality, TrustDim
from verisched.env import Simulation
from verisched.policy import CandidateView
from verisched.probes import ProbeIssuer
from verisched.streams import PROBES, RngStreams
from verisched.trust import TrustState

DIMS = list(TrustDim)


def small(seed: int = 5, horizon: float = 30.0, **probe_kw) -> SimConfig:
    cfg = replace(SimConfig(), horizon_s=horizon, seed=seed)
    cfg = cfg.with_zones(n_zones=2, move_probability=0.5, trust_mode="shared")
    return cfg.with_probes(True, **probe_kw)


def view(node_id: str, evidence: int = 0) -> CandidateView:
    """A candidate carrying `evidence` observations. Uncertainty is derived from the trust
    record, never set directly, so a stranger is built by having no record at all."""
    trust = None
    if evidence:
        state = TrustState(node_id, "op00", TrustConfig(), 0.0)
        for _ in range(evidence):
            state.observe(TrustDim.AVAILABILITY, 1.0, 0.0)
        trust = state.read(0.0)
    return CandidateView(node_id=node_id, advert=None, trust=trust,
                         predicted_contact_s=10.0, dispute_flagged=False)


# -- targeting ------------------------------------------------------------------------

def test_probe_targets_are_spread_not_repeated():
    """The bug this guards against is D-19's, one level up.

    Picking by max(uncertainty) sends every probe to the same node, because never-scored nodes
    all sit at exactly 1.0 and max returns the first. Round-robin over the least-probed node is
    the fix, and without a test it is one refactor away from regressing.
    """
    cfg = small()
    issuer = ProbeIssuer(cfg, RngStreams(1).stream(PROBES), "rsu-zone0", 0)
    candidates = [view(f"n{i}") for i in range(5)]
    for _ in range(20):
        target = issuer._pick(candidates, exclude=set())
        issuer.issued_to[target] = issuer.issued_to.get(target, 0) + 1
    assert len(issuer.issued_to) == 5, "every candidate should have been probed"
    assert max(issuer.issued_to.values()) - min(issuer.issued_to.values()) <= 1


def test_probes_stop_at_the_cap_and_skip_the_well_evidenced():
    cfg = small(max_per_node=2)
    issuer = ProbeIssuer(cfg, RngStreams(1).stream(PROBES), "rsu-zone0", 0)
    stranger, known = view("new"), view("old", evidence=200)
    for _ in range(2):
        assert issuer._pick([stranger, known], exclude=set()) == "new"
        issuer.issued_to["new"] = issuer.issued_to.get("new", 0) + 1
    assert issuer._pick([stranger, known], exclude=set()) is None, (
        "capped stranger and a graduated node leave nobody to probe"
    )


# -- indistinguishability -------------------------------------------------------------

def test_a_probe_is_shaped_exactly_like_a_safety_critical_task():
    """If a node can tell probes apart it answers them and drops the real work, and the whole
    mechanism inverts into a way of buying trust cheaply."""
    cfg = small()
    issuer = ProbeIssuer(cfg, RngStreams(1).stream(PROBES), "rsu-zone0", 0)
    spec = cfg.tasks.classes[Criticality.SAFETY_CRITICAL]
    probe = issuer._make(0.0)
    assert probe.criticality is Criticality.SAFETY_CRITICAL
    assert probe.deadline_s == spec.deadline_s
    assert 0.8 <= probe.compute_mcycles / spec.compute_mcycles <= 1.25
    assert 0.8 <= probe.input_mb / spec.input_mb <= 1.25


def test_the_node_is_never_told_which_tasks_are_probes():
    """behaviour() is the node's only view of a task it has been given. If is_probe ever
    reaches it, an attacker can answer challenges and drop the real work."""
    import inspect

    from verisched.attackers import AttackerProfile

    params = inspect.signature(AttackerProfile.behaviour).parameters
    assert "task" not in params and "is_probe" not in params


# -- evidence ---------------------------------------------------------------------------

def test_probes_verify_correctness_without_spending_a_verifier():
    """Probes are checked against the issuer's stored answer, so they must not trigger a single
    duplicate execution. That is the whole economic argument for them: correctness is the one
    dimension that otherwise costs a second node's capacity.

    Asserted on the spot-check path directly rather than on run totals. Probes do shift those
    totals a little - they generate evidence, which lowers uncertainty, which lowers the
    probation spot-check bias - and a test that compared run totals would be reading that
    second-order effect rather than the property it means to pin down.
    """
    sim = Simulation(small(seed=7, horizon=5.0), policy_name="trust_threshold")
    zone = sim.zones[0]
    probe = zone.probe._make(0.0)
    assert sim._maybe_spot_check(zone, probe, None, None, 0.0) is True, (
        "a probe must come back verified"
    )
    assert sim.metrics.spot_checks == 0
    assert sim.metrics.spot_check_cost_s == 0.0, "a probe consumed a verifier's capacity"


def test_probes_do_not_enter_the_vehicle_facing_metrics():
    """A probe carries no vehicle's work. Counting one as safety-critical traffic would let
    the probe rate silently move every headline rate."""
    on = Simulation(small(seed=9).with_probes(True), policy_name="trust_threshold").run()
    off = Simulation(small(seed=9).with_probes(False), policy_name="trust_threshold").run()
    assert on.probes_issued > 0 and off.probes_issued == 0
    assert (on.per_class[Criticality.SAFETY_CRITICAL].generated
            == off.per_class[Criticality.SAFETY_CRITICAL].generated), (
        "probes changed how many safety-critical tasks the vehicles generated"
    )


def test_probe_attestation_still_crosses_an_operator_boundary():
    """The RSU issues the probe and counter-signs it, so it must not also attest it."""
    sim = Simulation(small(seed=11, horizon=40.0), policy_name="trust_threshold")
    sim.run()
    probe_receipts = [
        r for ledger in sim.ledgers for r in ledger.receipts
        if r.task_id.startswith(("z0p", "z1p"))
    ]
    assert probe_receipts, "no probe receipts were written"
    for receipt in probe_receipts:
        assert receipt.attestor_operator != receipt.subject_operator
        assert receipt.attestor_rsu_id != receipt.vehicle_id, (
            "the issuing RSU attested its own probe - one party doing all three roles"
        )


# -- evidence-weighted trust -----------------------------------------------------------

def test_no_evidence_reads_as_the_prior():
    cfg = replace(TrustConfig(), evidence_weighted=True)
    state = TrustState("n", "op", cfg, 0.0)
    assert state.read(0.0).weighted({d: 0.25 for d in DIMS}) == pytest.approx(cfg.prior)


def test_an_unmeasured_dimension_stops_diluting_the_measured_ones():
    """The measured defect: correctness holds the largest safety-critical weight and arrives an
    order of magnitude less often than the other three, so it sat near the prior and dragged
    honest nodes below the floor."""
    cfg = replace(TrustConfig(), evidence_weighted=True)
    state = TrustState("n", "op", cfg, 0.0)
    for _ in range(40):
        for dim in (TrustDim.TIMELINESS, TrustDim.HONESTY, TrustDim.AVAILABILITY):
            state.observe(dim, 1.0, 0.0)
    weights = {TrustDim.CORRECTNESS: 0.35, TrustDim.TIMELINESS: 0.30,
               TrustDim.HONESTY: 0.20, TrustDim.AVAILABILITY: 0.15}
    weighted = state.read(0.0).weighted(weights)
    unweighted = sum(weights[d] * state.values[d] for d in DIMS)
    assert weighted > unweighted, (
        "a dimension nobody has measured should not hold a third of the score"
    )


def test_evidence_weighting_does_not_invent_trust():
    """It redistributes weight; it must never score a node above its best measured dimension."""
    cfg = replace(TrustConfig(), evidence_weighted=True)
    state = TrustState("n", "op", cfg, 0.0)
    for _ in range(30):
        state.observe(TrustDim.TIMELINESS, 1.0, 0.0)
        state.observe(TrustDim.HONESTY, 0.0, 0.0)
    snapshot = state.read(0.0)
    weighted = snapshot.weighted({d: 0.25 for d in DIMS})
    assert min(snapshot.values.values()) <= weighted <= max(snapshot.values.values())


# -- class segmentation ------------------------------------------------------------------

def test_class_evidence_does_not_leak_between_classes():
    """The leak this closes: an attacker that defects only on safety-critical work banks
    genuine correctness on the other three quarters of its traffic and carries it into the
    safety-critical score. Measured at 0.607 against honest nodes' 0.552."""
    cfg = replace(TrustConfig(), class_segmented=True, evidence_weighted=False)
    state = TrustState("n", "op", cfg, 0.0)
    for _ in range(30):
        state.observe(TrustDim.CORRECTNESS, 1.0, 0.0, criticality=Criticality.BEST_EFFORT)
    best = state.read(0.0, Criticality.BEST_EFFORT).values[TrustDim.CORRECTNESS]
    critical = state.read(0.0, Criticality.SAFETY_CRITICAL).values[TrustDim.CORRECTNESS]
    assert best > cfg.prior
    assert critical == pytest.approx(cfg.prior), (
        "cheap-traffic reputation reached the safety-critical score"
    )


def test_segmentation_is_off_unless_asked_for():
    cfg = replace(TrustConfig(), class_segmented=False)
    state = TrustState("n", "op", cfg, 0.0)
    for _ in range(20):
        state.observe(TrustDim.CORRECTNESS, 1.0, 0.0, criticality=Criticality.BEST_EFFORT)
    assert state.read(0.0, Criticality.SAFETY_CRITICAL).values[TrustDim.CORRECTNESS] > cfg.prior


def test_the_global_book_still_sees_everything():
    """Segmented and unsegmented reads are an ablation pair, so both have to be available from
    the same run rather than one being derived from the other."""
    cfg = replace(TrustConfig(), class_segmented=True)
    state = TrustState("n", "op", cfg, 0.0)
    for _ in range(10):
        state.observe(TrustDim.HONESTY, 1.0, 0.0, criticality=Criticality.EFFICIENCY)
    assert state.mass[TrustDim.HONESTY] == pytest.approx(10.0)
    assert state.segments[Criticality.EFFICIENCY].mass[TrustDim.HONESTY] == pytest.approx(10.0)
    assert Criticality.SAFETY_CRITICAL not in state.segments


def test_probes_are_the_only_safety_critical_evidence_a_stranger_can_get():
    """Why D-27 and D-28 are one design and not two. Under segmentation, safety-critical trust
    needs safety-critical evidence, which needs safety-critical work, which needs the trust -
    the cold-start deadlock of D-14, one level up. Probes are the only way in."""

    def sc_evidence_coverage(cfg) -> int:
        sim = Simulation(cfg, policy_name="trust_threshold")
        sim.run()
        return sum(
            1 for ledger in sim.ledgers for st in getattr(ledger, "world", {}).values()
            if Criticality.SAFETY_CRITICAL in st.segments
        )

    base = small(seed=13, horizon=40.0).with_class_segmented_trust(True)
    with_probes = sc_evidence_coverage(base.with_probes(True, rate_per_zone=6.0))
    without = sc_evidence_coverage(base.with_probes(False))
    assert with_probes > 0, "no node ever acquired safety-critical evidence"
    assert with_probes > without, "probes did not widen safety-critical evidence coverage"
