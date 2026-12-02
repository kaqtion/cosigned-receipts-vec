"""Graph encoders, the pointer actor, and the centralised critic.

The graph for one decision (D-30) holds every vehicle in the zone, every candidate fog node, and
a feature vector on each vehicle-to-node link: latency, bandwidth, distance, connection time,
whether the link is direct radio, and whether the node is already serving that vehicle. The
default encoder runs three attention passes over it:

  * **fog <- fog** - each candidate's embedding depends on the others, as before D-30;
  * **fog <- vehicles** - a node learns which vehicles can hear it and which it is already
    serving, i.e. how contended it is. Masked to vehicles actually in radio range;
  * **requester <- fog** - the vehicle asking attends over the candidates through its own link to
    each, which is where "this node is close but I am driving away from it" becomes representable.

Nothing has a dimension that depends on how many vehicles or nodes there are, so the same weights
handle any population.

The action head is pointer-style: candidates are scored against a query built from the task and
the requester's embedding, plus two extra logits - run it on board, or transfer it to the
neighbouring zone's agent (D-31). Transfer is masked when it is not allowed.

**The critic is centralised** (D-31). It sees a summary of every zone as well as the local
decision, which is what MAPPO means by the term. The actor never reads that summary, so execution
stays decentralised: an agent acting at run time needs only what its own RSU can see.

Two axes are configurable, and together they are the brief's ablation set.

``encoder``
    ``gat``  the three attention passes above.
    ``mlp``  the same per-candidate information - including the requester's link to each node -
             with no attention anywhere. The "MAPPO without GNN" baseline: if graph reasoning is
             doing nothing, the two should match.

``trust_placement`` - where the attested block reaches the network:
    ``feature``  in the fog-node feature vector. The control.
    ``gate``     removed from the features and routed through a learned ``phi`` into the attention
                 logits wherever a fog node is attended *to* (fog<-fog and requester<-fog).
    ``both``     a capacity reference, not a placement claim.
    ``none``     no trust at all: "GNN-MAPPO without blockchain trust".
    ``scalar``   the four dimensions collapsed to one number plus uncertainty: "GNN-MAPPO with
                 scalar trust".
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from verisched.learning.features import (
    ADVERTISED,
    ADVERTISED_FEATURES,
    ATTESTED,
    ATTESTED_FEATURES,
    CANDIDATE_FEATURES,
    GLOBAL_FEATURES,
    SCALAR_TRUST_FEATURES,
    TASK_FEATURES,
    TRUST_DIMS,
    UNCERTAINTY,
)
from verisched.vehicles import EDGE_FEATURES, EDGE_IN_RANGE, RSU_FEATURES, VEHICLE_FEATURES

PLACEMENTS = ("feature", "gate", "both", "none", "scalar")
ENCODERS = ("gat", "mlp")
_MASKED = -1e9


def input_width(trust_placement: str) -> int:
    """How wide the per-node input is once the placement has had its say."""
    if trust_placement in ("feature", "both"):
        return CANDIDATE_FEATURES
    if trust_placement == "scalar":
        return SCALAR_TRUST_FEATURES
    return ADVERTISED_FEATURES  # gate and none both hide trust from the node features


def node_input(nodes: torch.Tensor, trust_placement: str) -> torch.Tensor:
    """Slice or collapse the attested block according to the placement."""
    if trust_placement in ("feature", "both"):
        return nodes
    if trust_placement == "scalar":
        aggregate = nodes[..., TRUST_DIMS].mean(dim=-1, keepdim=True)
        return torch.cat([nodes[..., ADVERTISED], aggregate, nodes[..., UNCERTAINTY]], dim=-1)
    return nodes[..., ADVERTISED]


def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax that gives exactly zero weight to masked entries and zero *output* when a row
    is entirely masked - a fog node no vehicle can hear receives no vehicle message at all,
    rather than a uniform average over vehicles it cannot reach."""
    weights = torch.softmax(logits.masked_fill(~mask, _MASKED), dim=dim) * mask
    return weights / (weights.sum(dim=dim, keepdim=True) + 1e-9)


def _heads(shape_heads: int, head_dim: int) -> nn.Parameter:
    p = nn.Parameter(torch.empty(shape_heads, head_dim))
    nn.init.xavier_uniform_(p)
    return p


class GATEncoder(nn.Module):
    """Heterogeneous multi-head attention over vehicles, fog nodes and their links."""

    def __init__(self, hidden: int = 64, heads: int = 4,
                 trust_placement: str = "feature") -> None:
        super().__init__()
        if trust_placement not in PLACEMENTS:
            raise ValueError(f"trust_placement must be one of {PLACEMENTS}")
        self.trust_placement = trust_placement
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads

        self.project = nn.Linear(input_width(trust_placement), hidden)
        self.project_vehicle = nn.Linear(VEHICLE_FEATURES, hidden)
        self.project_edge = nn.Linear(EDGE_FEATURES, hidden)
        self.project_rsu = nn.Linear(RSU_FEATURES, hidden)

        k, d = heads, self.head_dim
        self.ff_src, self.ff_dst = _heads(k, d), _heads(k, d)
        self.qr_req, self.qr_rsu = _heads(k, d), _heads(k, d)
        self.fv_fog, self.fv_veh, self.fv_edge = _heads(k, d), _heads(k, d), _heads(k, d)
        self.qf_req, self.qf_fog, self.qf_edge = _heads(k, d), _heads(k, d), _heads(k, d)

        self.fog_out = nn.Linear(2 * hidden, hidden)
        self.req_out = nn.Linear(hidden, hidden)
        self.rsu_out = nn.Linear(hidden, hidden)

        # phi: the learned gate on attested provenance. One term per head, added to the logit
        # of every attention pass in which a fog node is the one being attended to.
        self.phi = None
        if trust_placement in ("gate", "both"):
            self.phi = nn.Sequential(
                nn.Linear(ATTESTED_FEATURES, hidden // 2), nn.ReLU(),
                nn.Linear(hidden // 2, heads),
            )
        self.norm = nn.LayerNorm(hidden)
        self.norm_req = nn.LayerNorm(hidden)

    def forward(self, nodes: torch.Tensor, vehicles: torch.Tensor, edges: torch.Tensor,
                node_mask: torch.Tensor = None, rsus: torch.Tensor = None,
                rsu_mask: torch.Tensor = None):
        """nodes [B,n,F], vehicles [B,m,V], edges [B,m,n,E], rsus [B,2,R] ->
        (fog [B,n,H], requester [B,H], requester-edge [B,n,H], transfer-target RSU [B,H]).

        ``node_mask`` [B,n] marks real candidates when a training batch has been padded to a
        common width; padded nodes are never attended to.
        """
        b, n, _ = nodes.shape
        if node_mask is None:
            node_mask = torch.ones(b, n, dtype=torch.bool)
        m = vehicles.shape[1]
        k, d, h_dim = self.heads, self.head_dim, self.hidden

        hf = self.project(node_input(nodes, self.trust_placement))       # [B,n,H]
        hv = self.project_vehicle(vehicles)                              # [B,m,H]
        he = self.project_edge(edges)                                    # [B,m,n,H]
        hf_k = hf.view(b, n, k, d)
        hv_k = hv.view(b, m, k, d)
        he_k = he.view(b, m, n, k, d)
        gate = self.phi(nodes[..., ATTESTED]) if self.phi is not None else None  # [B,n,K]

        # fog <- fog
        logits = ((hf_k * self.ff_src).sum(-1).unsqueeze(2)
                  + (hf_k * self.ff_dst).sum(-1).unsqueeze(1))           # [B,i,j,K]
        if gate is not None:
            logits = logits + gate.unsqueeze(1)
        alpha = _masked_softmax(F.leaky_relu(logits, 0.2),
                                node_mask[:, None, :, None].expand_as(logits), dim=2)
        msg_ff = torch.einsum("bijk,bjkd->bikd", alpha, hf_k).reshape(b, n, h_dim)

        # fog <- vehicles, through the edge between them, masked to radio range
        edge_t = he_k.permute(0, 2, 1, 3, 4)                             # [B,n,m,K,D]
        logits = ((hf_k * self.fv_fog).sum(-1).unsqueeze(2)
                  + (hv_k * self.fv_veh).sum(-1).unsqueeze(1)
                  + (edge_t * self.fv_edge).sum(-1))                     # [B,n,m,K]
        mask = (edges[..., EDGE_IN_RANGE] > 0.5).permute(0, 2, 1).unsqueeze(-1)
        alpha = _masked_softmax(F.leaky_relu(logits, 0.2), mask.expand_as(logits), dim=2)
        msg_fv = torch.einsum("bnmk,bnmkd->bnkd", alpha,
                              hv_k.unsqueeze(1) + edge_t).reshape(b, n, h_dim)

        fog = self.norm(F.elu(hf + self.fog_out(torch.cat([msg_ff, msg_fv], dim=-1))))
        fog_k = fog.view(b, n, k, d)

        # requester <- fog, through the requester's own link to each node. Unmasked: a node out
        # of radio range is still reachable over the backhaul, just slower, and the edge says so.
        req = hv[:, 0]
        req_edge_k = he_k[:, 0]                                          # [B,n,K,D]
        logits = ((req.view(b, k, d) * self.qf_req).sum(-1).unsqueeze(1)
                  + (fog_k * self.qf_fog).sum(-1)
                  + (req_edge_k * self.qf_edge).sum(-1))                 # [B,n,K]
        if gate is not None:
            logits = logits + gate
        alpha = _masked_softmax(F.leaky_relu(logits, 0.2),
                                node_mask[:, :, None].expand_as(logits), dim=1)
        msg_q = torch.einsum("bnk,bnkd->bkd", alpha, fog_k + req_edge_k).reshape(b, h_dim)

        # requester <- RSUs (D-35): its own zone and the one it is heading into, so the choice
        # between here and there is made knowing something about there.
        hr = self.project_rsu(rsus)                                      # [B,2,H]
        hr_k = hr.view(b, 2, k, d)
        logits = ((req.view(b, k, d) * self.qr_req).sum(-1).unsqueeze(1)
                  + (hr_k * self.qr_rsu).sum(-1))                        # [B,2,K]
        alpha = _masked_softmax(F.leaky_relu(logits, 0.2),
                                rsu_mask[:, :, None].expand_as(logits), dim=1)
        msg_r = torch.einsum("brk,brkd->bkd", alpha, hr_k).reshape(b, h_dim)

        requester = self.norm_req(F.elu(req + self.req_out(msg_q) + self.rsu_out(msg_r)))
        return fog, requester, he[:, 0], hr[:, 1]


class MLPEncoder(nn.Module):
    """Same inputs, no attention: each candidate is encoded from its own features and the
    requester's link to it, in isolation.

    The point of this arm is to isolate what graph reasoning buys. A pointer head on top of
    independent embeddings can still rank candidates using everything about the requester's own
    link; what it cannot do is let one node's representation depend on the others, or on which
    other vehicles are competing for it.
    """

    def __init__(self, hidden: int = 64, heads: int = 4,
                 trust_placement: str = "feature") -> None:
        super().__init__()
        if trust_placement not in PLACEMENTS:
            raise ValueError(f"trust_placement must be one of {PLACEMENTS}")
        self.trust_placement = trust_placement
        self.phi = None
        self.project = nn.Linear(input_width(trust_placement) + EDGE_FEATURES, hidden)
        self.net = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden))
        self.project_vehicle = nn.Linear(VEHICLE_FEATURES + 2 * RSU_FEATURES, hidden)
        self.project_edge = nn.Linear(EDGE_FEATURES, hidden)
        self.project_rsu = nn.Linear(RSU_FEATURES, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.norm_req = nn.LayerNorm(hidden)

    def forward(self, nodes: torch.Tensor, vehicles: torch.Tensor, edges: torch.Tensor,
                node_mask: torch.Tensor = None, rsus: torch.Tensor = None,
                rsu_mask: torch.Tensor = None):
        own = torch.cat([node_input(nodes, self.trust_placement), edges[:, 0]], dim=-1)
        fog = self.norm(F.elu(self.net(self.project(own))))
        # The RSU rows are concatenated rather than attended over: the same information the
        # GAT gets, without graph reasoning.
        req_in = torch.cat([vehicles[:, 0], rsus.flatten(1)], dim=-1)
        requester = self.norm_req(F.elu(self.project_vehicle(req_in)))
        return fog, requester, self.project_edge(edges[:, 0]), self.project_rsu(rsus[:, 1])


def make_encoder(kind: str, hidden: int, heads: int, trust_placement: str) -> nn.Module:
    if kind == "gat":
        return GATEncoder(hidden, heads, trust_placement)
    if kind == "mlp":
        return MLPEncoder(hidden, heads, trust_placement)
    raise ValueError(f"encoder must be one of {ENCODERS}")


def _single_vehicle_graph(nodes: torch.Tensor) -> tuple:
    """A requester with no features and every node reachable. Used when a caller supplies only
    candidate features, which keeps ``net(nodes, task)`` working for tests and old scripts."""
    b, n, _ = nodes.shape
    vehicles = torch.zeros(b, 1, VEHICLE_FEATURES)
    vehicles[..., -1] = 1.0
    edges = torch.zeros(b, 1, n, EDGE_FEATURES)
    edges[..., EDGE_IN_RANGE] = 1.0
    return vehicles, edges


class SchedulerNet(nn.Module):
    """Actor (pointer over candidates + on-board + transfer) and centralised critic."""

    def __init__(self, hidden: int = 64, heads: int = 4,
                 trust_placement: str = "feature", encoder: str = "gat") -> None:
        super().__init__()
        self.hidden = hidden
        self.trust_placement = trust_placement
        self.encoder_kind = encoder
        self.encoder = make_encoder(encoder, hidden, heads, trust_placement)
        self.task_embed = nn.Sequential(
            nn.Linear(TASK_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.query = nn.Linear(2 * hidden, hidden)
        self.local_logit = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.transfer_logit = nn.Sequential(
            nn.Linear(4 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.keep_logit = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        # Centralised critic (D-31): the local context plus a summary of every zone.
        self.global_embed = nn.Sequential(nn.Linear(GLOBAL_FEATURES, hidden), nn.ReLU())
        self.critic = nn.Sequential(
            nn.Linear(4 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def forward(self, nodes: torch.Tensor, task: torch.Tensor,
                vehicles: torch.Tensor = None, edges: torch.Tensor = None,
                global_state: torch.Tensor = None, transfer_ok: torch.Tensor = None,
                node_mask: torch.Tensor = None, rsus: torch.Tensor = None,
                rsu_mask: torch.Tensor = None, keep_ok: torch.Tensor = None):
        """-> (logits [B, n+3], value [B]). The last three are on-board, transfer and keep.

        Accepts a single unbatched decision too ([n, F] / [T] ...), for the run-time path.
        """
        single = nodes.dim() == 2
        if single:
            nodes, task = nodes.unsqueeze(0), task.unsqueeze(0)
            vehicles = None if vehicles is None else vehicles.unsqueeze(0)
            edges = None if edges is None else edges.unsqueeze(0)
            global_state = None if global_state is None else global_state.unsqueeze(0)
            transfer_ok = None if transfer_ok is None else transfer_ok.reshape(1)
            rsus = None if rsus is None else rsus.unsqueeze(0)
            rsu_mask = None if rsu_mask is None else rsu_mask.unsqueeze(0)
            keep_ok = None if keep_ok is None else keep_ok.reshape(1)
        b = nodes.shape[0]
        if vehicles is None or edges is None:
            vehicles, edges = _single_vehicle_graph(nodes)
        if global_state is None:
            global_state = torch.zeros(b, GLOBAL_FEATURES)
        if transfer_ok is None:
            transfer_ok = torch.zeros(b, dtype=torch.bool)
        if node_mask is None:
            node_mask = torch.ones(b, nodes.shape[1], dtype=torch.bool)
        if rsus is None or rsu_mask is None:
            rsus = torch.zeros(b, 2, RSU_FEATURES)
            rsu_mask = torch.zeros(b, 2, dtype=torch.bool)
        if keep_ok is None:
            keep_ok = torch.zeros(b, dtype=torch.bool)

        fog, requester, req_edge, target_rsu = self.encoder(
            nodes, vehicles, edges, node_mask, rsus, rsu_mask)
        task_vec = self.task_embed(task)
        query = self.query(torch.cat([task_vec, requester], dim=-1))
        keys = fog + req_edge
        pointer = torch.einsum("bnh,bh->bn", keys, query) / (self.hidden ** 0.5)
        pointer = pointer.masked_fill(~node_mask, _MASKED)

        weights = node_mask.float().unsqueeze(-1)
        pooled = (fog * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        context = torch.cat([pooled, task_vec, requester], dim=-1)
        local = self.local_logit(context)
        transfer = self.transfer_logit(torch.cat([context, target_rsu], dim=-1)).masked_fill(
            ~transfer_ok.bool().reshape(b, 1), _MASKED)
        keep = self.keep_logit(context).masked_fill(~keep_ok.bool().reshape(b, 1), _MASKED)
        value = self.critic(torch.cat([context, self.global_embed(global_state)], dim=-1))
        logits = torch.cat([pointer, local, transfer, keep], dim=1)
        value = value.squeeze(-1)
        if single:
            return logits.squeeze(0), value.squeeze(0)
        return logits, value
