"""Policy-layer tests: the provenance split and the shared eligibility mask.

The first test is the one that protects the project's central claim. If a scheduler could
reach true node state, every result after it would be measuring a different problem.
"""

from __future__ import annotations

import random

from verisched.attackers import make_profile
from verisched.baselines import MinimumCompletionTime, RoundRobin
from verisched.config import AttackConfig, SimConfig
from verisched.enums import Criticality, TrustDim
from verisched.nodes import ComputeNode
from verisched.policy import CandidateView, eligible_candidates
from verisched.tasks import Task
from verisched.trust import TrustView


def _task(criticality=Criticality.SAFETY_CRITICAL) -> Task:
    return Task("t1", "v1", criticality, 0.0, 0.04, 30.0, 0.05, 0.01)


def _view(node_id="fog-1", trust_value=0.8, uncertainty=0.1, violations=0, contact=10.0,
          advert=None) -> CandidateView:
    trust = None
    if trust_value is not None:
        trust = TrustView(
            node_id=node_id,
            operator_id="op1",
            values={d: trust_value for d in TrustDim},
            uncertainty=uncertainty,
            evidence_count=20,
            violations=violations,
            as_of=0.0,
        )
    node = ComputeNode(node_id, "op1", 0.0, 100.0, 2.0, 60.0, 100.0, make_profile(AttackConfig(), False))
    return CandidateView(node_id, advert or node.advertise(0.0).as_claim(), trust, contact)


def test_candidate_view_carries_no_ground_truth():
    """A CandidateView must expose only self-reported state and attested history. The liar's
    advertisement must be indistinguishable, to the scheduler, from an honest one."""
    liar = ComputeNode("fog-liar", "op1", 0.0, 100.0, 2.0, 60.0, 300.0,
                       make_profile(AttackConfig(), True))
    claim = liar.advertise(0.0).as_claim()
    assert claim.truthful is True, (
        "as_claim() must strip the ground-truth flag: a scheduler that could read "
        "commitment.truthful would trivially solve the problem the project is about"
    )
    view = CandidateView("fog-liar", claim, None, 10.0)
    exposed = set(vars(view))
    # dispute_flagged is detector output and rides here rather than on TrustView (D-16), but
    # it is still only attested state - nothing on this object is ground truth. `link` is the
    # requesting vehicle's radio link (D-30): positions and link quality an RSU measures, with
    # connection time built from the node's *predicted* stay, never its true departure. `twin`
    # (D-44) is built only from what RSUs observe - the work they assigned the node, delivery
    # times on receipts, and their own link predictions - with the node's claimed CPU as a cap.
    assert exposed == {"node_id", "advert", "trust", "predicted_contact_s", "dispute_flagged",
                       "link", "twin"}


def test_mct_prefers_the_liar():
    """The motivating result, as a unit test. MCT minimises a number the candidate wrote
    about itself, so the node that writes the best number wins — by construction."""
    cfg = SimConfig()
    honest = ComputeNode("fog-honest", "op1", 0.0, 100.0, 4.0, 90.0, 40.0,
                         make_profile(cfg.attack, False))
    liar = ComputeNode("fog-liar", "op1", 0.0, 100.0, 1.3, 25.0, 380.0,
                       make_profile(cfg.attack, True))
    # The liar is genuinely the worse node on every axis, and is already deeply queued.
    liar.queue_free_at = 5.0

    views = [
        CandidateView(honest.node_id, honest.advertise(0.0).as_claim(), None, 10.0),
        CandidateView(liar.node_id, liar.advertise(0.0).as_claim(), None, 10.0),
    ]
    choice = MinimumCompletionTime(cfg).select(_task(), views, 0.0)
    assert choice is not None and choice.node_id == "fog-liar"


def test_round_robin_ignores_advertisements():
    """The control: a policy that reads nothing cannot be steered by a lie."""
    cfg = SimConfig()
    policy = RoundRobin(cfg)
    views = [_view("fog-a"), _view("fog-b")]
    picks = {policy.select(_task(), views, 0.0).node_id for _ in range(2)}
    assert picks == {"fog-a", "fog-b"}


def test_trust_floor_excludes_low_trust_from_safety_critical():
    cfg = SimConfig()
    floor = cfg.tasks.classes[Criticality.SAFETY_CRITICAL].trust_floor
    low = _view("fog-low", trust_value=floor - 0.2)
    high = _view("fog-high", trust_value=floor + 0.2)
    eligible = eligible_candidates(_task(), [low, high], cfg)
    assert [c.node_id for c in eligible] == ["fog-high"]


def test_unknown_node_is_ineligible_for_floored_classes_but_fine_for_best_effort():
    """The Fog-B case: unknown is not the same as trusted, and not the same as condemned."""
    cfg = SimConfig()
    unknown = _view("fog-new", trust_value=None)
    assert eligible_candidates(_task(Criticality.SAFETY_CRITICAL), [unknown], cfg) == []
    assert len(eligible_candidates(_task(Criticality.BEST_EFFORT), [unknown], cfg)) == 1


def test_violations_permanently_bar_safety_critical_work():
    cfg = SimConfig()
    caught = _view("fog-caught", trust_value=0.95, violations=1)
    assert eligible_candidates(_task(Criticality.SAFETY_CRITICAL), [caught], cfg) == []
    assert len(eligible_candidates(_task(Criticality.EFFICIENCY), [caught], cfg)) == 1


def test_no_trust_control_has_no_mask():
    """The control must not get the eligibility floor for free (D-06)."""
    cfg = SimConfig().no_trust()
    low = _view("fog-low", trust_value=0.01)
    assert len(eligible_candidates(_task(), [low], cfg)) == 1


def test_mask_is_identical_across_policies():
    """The mask lives outside the policies, so no variant can opt in or out of it."""
    cfg = SimConfig()
    views = [_view(f"fog-{i}", trust_value=0.3 + i * 0.2) for i in range(4)]
    first = eligible_candidates(_task(), views, cfg)
    for _ in range(3):
        assert [c.node_id for c in eligible_candidates(_task(), views, cfg)] == [
            c.node_id for c in first
        ]
