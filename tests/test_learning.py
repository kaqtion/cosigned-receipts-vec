"""Learned-scheduler tests.

Skipped when torch is absent, so the simulator's test suite still runs on a default install.

The ones that matter are the ablation invariants. A placement comparison is only meaningful if
both arms see the same information and have comparable capacity - otherwise "the gate is
better" could just mean "the gate arm knows more" or "the gate arm is bigger".
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from verisched.learning.features import (  # noqa: E402
    ADVERTISED, ATTESTED, CANDIDATE_FEATURES, GLOBAL_FEATURES, TASK_FEATURES,
)
from verisched.learning.model import ENCODERS, PLACEMENTS, SchedulerNet  # noqa: E402
from verisched.vehicles import (  # noqa: E402
    EDGE_FEATURES, EDGE_IN_RANGE, RSU_FEATURES, VEHICLE_FEATURES,
)


def _inputs(n: int = 8):
    return torch.randn(n, CANDIDATE_FEATURES), torch.randn(TASK_FEATURES)


def _graph(n: int = 6, m: int = 4, transfer: bool = True, keep: bool = True):
    edges = torch.rand(m, n, EDGE_FEATURES)
    edges[..., EDGE_IN_RANGE] = 1.0
    return dict(nodes=torch.randn(n, CANDIDATE_FEATURES), task=torch.randn(TASK_FEATURES),
                vehicles=torch.randn(m, VEHICLE_FEATURES), edges=edges,
                global_state=torch.randn(GLOBAL_FEATURES), transfer_ok=torch.tensor(transfer),
                rsus=torch.randn(2, RSU_FEATURES), rsu_mask=torch.tensor([True, True]),
                keep_ok=torch.tensor(keep))


def test_every_placement_is_candidate_count_invariant():
    """The churning population's requirement: one set of weights, any number of candidates."""
    for encoder in ENCODERS:
        for placement in PLACEMENTS:
            net = SchedulerNet(trust_placement=placement, encoder=encoder)
            for n in (1, 7, 60):
                logits, value = net(*_inputs(n))
                assert logits.shape == (n + 3,), (encoder, placement)
                assert value.shape == ()


def test_vehicle_count_does_not_change_the_weights():
    """D-30: the same weights handle any number of vehicles in the zone."""
    net = SchedulerNet()
    for m in (1, 3, 16):
        logits, _ = net(**_graph(n=5, m=m))
        assert logits.shape == (8,)


def test_placements_have_comparable_capacity():
    """If the gate arm simply had more parameters, a win would say nothing about placement."""
    sizes = {p: sum(x.numel() for x in SchedulerNet(trust_placement=p).parameters())
             for p in PLACEMENTS}
    assert abs(sizes["gate"] - sizes["feature"]) / sizes["feature"] < 0.05, sizes


def test_gate_placement_responds_to_trust():
    """Trust is removed from the node features under `gate`, so if the gate did not work the
    model would be blind to it. Changing only the attested block must change the output."""
    net = SchedulerNet(trust_placement="gate")
    nodes, task = _inputs()
    trusted = nodes.clone()
    trusted[:, ATTESTED] = 1.0
    distrusted = nodes.clone()
    distrusted[:, ATTESTED] = 0.0
    with torch.no_grad():
        a, _ = net(trusted, task)
        b, _ = net(distrusted, task)
    assert not torch.allclose(a, b), "gate placement ignores the attested block entirely"


def test_feature_placement_also_responds_to_trust():
    """The control has to be a real control: it sees trust too, just somewhere else."""
    net = SchedulerNet(trust_placement="feature")
    nodes, task = _inputs()
    trusted, distrusted = nodes.clone(), nodes.clone()
    trusted[:, ATTESTED] = 1.0
    distrusted[:, ATTESTED] = 0.0
    with torch.no_grad():
        a, _ = net(trusted, task)
        b, _ = net(distrusted, task)
    assert not torch.allclose(a, b)


def test_gate_node_projection_never_sees_trust():
    """The structural claim: under `gate`, trust reaches the attention coefficient and nothing
    else. The projection that builds node embeddings takes only the advertised block."""
    net = SchedulerNet(trust_placement="gate")
    assert net.encoder.project.in_features == ADVERTISED.stop - ADVERTISED.start
    assert net.encoder.phi is not None
    feature_net = SchedulerNet(trust_placement="feature")
    assert feature_net.encoder.project.in_features == CANDIDATE_FEATURES
    assert feature_net.encoder.phi is None


def test_the_requester_link_reaches_the_decision():
    """D-30's point: a node the vehicle is driving away from should look different from one it
    is driving towards. Changing only the requester's edges must change the pointer scores."""
    for encoder in ENCODERS:
        net = SchedulerNet(encoder=encoder)
        g = _graph()
        far = dict(g)
        far["edges"] = g["edges"].clone()
        far["edges"][0, :, 3] = 0.0     # connection time collapses for the requester only
        with torch.no_grad():
            a, _ = net(**g)
            b, _ = net(**far)
        assert not torch.allclose(a[:-3], b[:-3]), encoder


def test_other_vehicles_matter_only_to_the_graph_encoder():
    """What separates GAT from the MLP baseline: contention. Other vehicles' links reach the
    GAT's fog embeddings; the MLP encodes each node from the requester's link alone."""
    g = _graph(m=4)
    busy = dict(g)
    busy["edges"] = g["edges"].clone()
    busy["edges"][1:, :, 5] = 1.0       # every other vehicle is already using every node
    with torch.no_grad():
        gat = SchedulerNet(encoder="gat")
        assert not torch.allclose(gat(**g)[0], gat(**busy)[0])
        mlp = SchedulerNet(encoder="mlp")
        assert torch.allclose(mlp(**g)[0], mlp(**busy)[0])


def test_transfer_and_keep_are_masked_when_not_allowed():
    net = SchedulerNet()
    with torch.no_grad():
        allowed, _ = net(**_graph(transfer=True, keep=True))
        barred, _ = net(**_graph(transfer=False, keep=False))
    assert allowed[-2] > -1e8 and allowed[-1] > -1e8
    assert barred[-2] < -1e8 and barred[-1] < -1e8


def test_the_transfer_decision_reads_the_zone_it_would_transfer_to():
    """D-35: without the target RSU's state, transfer was decided blind. Changing only what the
    neighbouring RSU reports must move the transfer logit, for both encoders."""
    for encoder in ENCODERS:
        net = SchedulerNet(encoder=encoder)
        g = _graph()
        busy = dict(g)
        busy["rsus"] = g["rsus"].clone()
        busy["rsus"][1] += 3.0
        with torch.no_grad():
            a, _ = net(**g)
            b, _ = net(**busy)
        assert not torch.isclose(a[-2], b[-2]), encoder


def test_a_masked_rsu_changes_nothing():
    """With one zone there is no transfer target; its row must be ignored, not averaged in."""
    net = SchedulerNet()
    g = _graph(transfer=False)
    g["rsu_mask"] = torch.tensor([True, False])
    other = dict(g)
    other["rsus"] = g["rsus"].clone()
    other["rsus"][1] += 7.0
    with torch.no_grad():
        a, _ = net(**g)
        b, _ = net(**other)
    assert torch.allclose(a[:-2], b[:-2], atol=1e-6)


def test_the_critic_is_centralised_and_the_actor_is_not():
    """D-31. The global summary must move the value estimate and must not move a single logit:
    that is what centralised training with decentralised execution means."""
    net = SchedulerNet()
    g = _graph()
    other = dict(g)
    other["global_state"] = g["global_state"] + 5.0
    with torch.no_grad():
        la, va = net(**g)
        lb, vb = net(**other)
    assert torch.allclose(la, lb), "the actor read the global state"
    assert not torch.allclose(va, vb), "the critic ignores the global state"


def test_attention_output_is_finite_when_no_vehicle_can_hear_a_node():
    """A fog node out of everyone's radio range gets no vehicle message, not a NaN."""
    net = SchedulerNet(trust_placement="gate")
    g = _graph()
    g["edges"][..., EDGE_IN_RANGE] = 0.0
    with torch.no_grad():
        logits, value = net(**g)
    assert torch.isfinite(logits[:-1]).all() and torch.isfinite(value)


def test_padding_a_training_batch_does_not_change_the_policy():
    """The trainer pads candidate counts to a common width. That is only a speed-up if every
    real action keeps exactly its log-probability, including on-board and transfer."""
    from verisched.learning.policy import Transition
    from verisched.learning.train import _stack
    net = SchedulerNet(trust_placement="gate")
    g = _graph(n=5, m=4)
    with torch.no_grad():
        logits, _ = net(**g)
        exact = torch.distributions.Categorical(logits=logits)
        for action in (0, 4, 5, 6, 7):     # a node, the last node, on-board, transfer, keep
            t = Transition(inputs=g, action=action, log_prob=0.0, value=0.0)
            inputs, actions = _stack([t], width=16)
            padded, _ = net(**inputs)
            got = torch.distributions.Categorical(logits=padded).log_prob(actions)[0]
            assert torch.isclose(got, exact.log_prob(torch.tensor(action)), atol=1e-5), action
