"""Dispute accounting (D-12, revised by D-16).

A disputed receipt — the node claims delivery, the vehicle did not counter-sign — scores
nobody's trust. That closes the hole the co-signing rule opened, where a selfish vehicle could
destroy an honest node's availability score by staying quiet. It opens an obvious one: a
dropper that reflexively files a false completion claim converts every drop into a dispute and
never accrues a penalty at all. So disputes are counted, and the counting has to say which side
was lying.

**The discriminator, and one that does not work.** The tempting rule is "a party with a high
dispute rate is lying". It fails, and the first implementation here failed exactly this way: an
honest vehicle served by many attackers accumulates disputes with many distinct nodes at a high
rate, and gets convicted for it. Dispute *rate* is symmetric between the two populations.

What separates them is **counterparty coverage** — the fraction of a party's distinct
counterparties it has recently disputed with. An adversary disputes with nearly everyone it
touches; a bystander disputes only with the adversarial minority it happens to meet. Coverage
separates them while adversaries are a minority; at parity it cannot, and that is a limit of
the mechanism rather than a tuning problem.

**Evidence decays, matching trust's memory model (D-16).** Counters are exponentially decayed
on a half-life rather than accumulated forever. With cumulative counts an unlucky honest party
that crossed the threshold once sits near it indefinitely, because nothing it does later can
dilute history fast enough — the detector would have a strictly longer memory than the trust
update it sits beside, which is incoherent. Decay also means `min_interactions` is a
recency-weighted mass, exactly as evidence mass is in `trust.py`.

**Two independent switches.** `path_enabled` controls whether a one-sided receipt scores nobody
(the dispute path). `detector_enabled` controls whether coverage flagging gates eligibility.
They are separate because the exposure results otherwise cannot be attributed: with both on,
a fog node is excluded by trust *and* by the detector, and there is no way to say which did the
work. Every trust variant is run with the detector off as well (D-16).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple

from verisched.config import DisputeConfig
from verisched.records import Receipt


@dataclass
class PartyRecord:
    """One party's pairwise interaction history, as decayed masses rather than counts."""

    interactions_with: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    disputes_with: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    flagged_at: Optional[float] = None
    """Live state: re-derived each epoch, so a party can be exonerated by peeling or by decay."""

    @property
    def flagged(self) -> bool:
        return self.flagged_at is not None

    @property
    def interactions(self) -> float:
        return sum(self.interactions_with.values())

    @property
    def disputes(self) -> float:
        return sum(self.disputes_with.values())

    @property
    def dispute_rate(self) -> float:
        return self.disputes / self.interactions if self.interactions else 0.0

    def decay(self, factor: float, floor: float) -> None:
        """Shrink every pairwise mass, dropping counterparties that have faded to nothing.

        Dropping them matters: coverage is a ratio over *distinct* counterparties, so a
        counterparty whose mass has decayed away must leave the denominator too, or coverage
        would keep shrinking as old partners linger at zero.
        """
        for book in (self.interactions_with, self.disputes_with):
            for counterparty in list(book):
                book[counterparty] *= factor
                if book[counterparty] < floor:
                    del book[counterparty]

    def residual(self, exclude: Set[str]) -> Tuple[float, float, int, float]:
        """Interactions, disputes, distinct disputing counterparties and coverage, counting
        only counterparties that are not already flagged."""
        interactions = sum(n for cp, n in self.interactions_with.items() if cp not in exclude)
        disputes = sum(n for cp, n in self.disputes_with.items() if cp not in exclude)
        disputing = sum(1 for cp in self.disputes_with if cp not in exclude)
        distinct = sum(1 for cp in self.interactions_with if cp not in exclude)
        coverage = disputing / distinct if distinct else 0.0
        return interactions, disputes, disputing, coverage


class DisputeRegistry:
    """Per-node and per-vehicle dispute accounting, plus the flagging rule.

    Lives in ledger world state: the counts derive from receipts every peer can see, so no
    agent has to be trusted to maintain them. Flags are re-derived on the ledger's refresh
    interval rather than per receipt — cheaper, and a fair model of derived state that peers
    agree on per epoch.
    """

    def __init__(self, cfg: DisputeConfig) -> None:
        self.cfg = cfg
        self.nodes: Dict[str, PartyRecord] = defaultdict(PartyRecord)
        self.vehicles: Dict[str, PartyRecord] = defaultdict(PartyRecord)
        self.urgent: Dict[str, PartyRecord] = defaultdict(PartyRecord)
        """Nodes' safety-critical receipts only, for the urgent detector (D-40)."""
        self._last_decay_at: Optional[float] = None

    # -- recording -----------------------------------------------------------------------------

    def record(self, receipt: Receipt, now: float) -> None:
        node = self.nodes[receipt.node_id]
        vehicle = self.vehicles[receipt.vehicle_id]
        node.interactions_with[receipt.vehicle_id] += 1.0
        vehicle.interactions_with[receipt.node_id] += 1.0
        if receipt.disputed:
            node.disputes_with[receipt.vehicle_id] += 1.0
            vehicle.disputes_with[receipt.node_id] += 1.0
        if receipt.urgent:
            book = self.urgent[receipt.node_id]
            book.interactions_with[receipt.vehicle_id] += 1.0
            if receipt.disputed:
                book.disputes_with[receipt.vehicle_id] += 1.0

    # -- flagging ------------------------------------------------------------------------------

    def recompute(self, now: float) -> None:
        """Decay the evidence, then re-derive every flag, peeling flagged counterparties away."""
        if not (self.cfg.detector_enabled or self.cfg.urgent_detector):
            return
        self._decay(now)
        for record in list(self.nodes.values()) + list(self.vehicles.values()):
            record.flagged_at = None
        if self.cfg.urgent_detector:
            cfg = self.cfg
            # A vehicle that disputes with most of the nodes it deals with is withholding, not
            # reporting: its disputes are left out, as the general detector's peeling does.
            withholding = {v for v, r in self.vehicles.items() if self._exceeds(r, set())}
            for record in self.urgent.values():
                if cfg.urgent_sticky and record.flagged:
                    continue
                interactions, disputes, disputing, coverage = record.residual(withholding)
                record.flagged_at = now if (
                    interactions >= cfg.urgent_min_interactions
                    and disputing >= cfg.min_counterparties
                    and coverage > cfg.urgent_coverage_threshold
                    and disputes / interactions > cfg.urgent_rate_threshold) else None
        if not self.cfg.detector_enabled:
            return

        for _ in range(self.cfg.max_rounds):
            changed = False
            flagged_vehicles = {v for v, r in self.vehicles.items() if r.flagged}
            for record in self.nodes.values():
                if not record.flagged and self._exceeds(record, flagged_vehicles):
                    record.flagged_at = now
                    changed = True
            flagged_nodes = {n for n, r in self.nodes.items() if r.flagged}
            for record in self.vehicles.values():
                if not record.flagged and self._exceeds(record, flagged_nodes):
                    record.flagged_at = now
                    changed = True
            if not changed:
                break

    def _decay(self, now: float) -> None:
        if self._last_decay_at is None:
            self._last_decay_at = now
            return
        elapsed = now - self._last_decay_at
        self._last_decay_at = now
        if elapsed <= 0.0 or self.cfg.decay_half_life_s <= 0.0:
            return
        factor = 0.5 ** (elapsed / self.cfg.decay_half_life_s)
        for record in (list(self.nodes.values()) + list(self.vehicles.values())
                       + list(self.urgent.values())):
            record.decay(factor, self.cfg.mass_floor)

    def _exceeds(self, record: PartyRecord, exclude: Set[str]) -> bool:
        cfg = self.cfg
        interactions, disputes, disputing, coverage = record.residual(exclude)
        if interactions < cfg.min_interactions or disputing < cfg.min_counterparties:
            return False
        if coverage <= cfg.coverage_threshold:
            # The discriminator. A bystander disputes with the adversarial minority it happens
            # to meet; an adversary disputes with nearly everyone it touches.
            return False
        return disputes / interactions > cfg.rate_threshold

    # -- queries --------------------------------------------------------------------------------

    def node_flagged(self, node_id: str) -> bool:
        if self.cfg.urgent_detector:
            record = self.urgent.get(node_id)
            if record and record.flagged:
                return True
        if not self.cfg.detector_enabled:
            return False
        record = self.nodes.get(node_id)
        return bool(record and record.flagged)

    def vehicle_flagged(self, vehicle_id: str) -> bool:
        if not self.cfg.detector_enabled:
            return False
        record = self.vehicles.get(vehicle_id)
        return bool(record and record.flagged)

    def resolves_in_favour_of_node(self, receipt: Receipt) -> bool:
        """Once a vehicle is flagged, its silence stops being treated as a claim.

        Without this, a flagged vehicle would go on neutralising the evidence stream of every
        node it touched — those nodes would never be scored, only endlessly disputed.

        Note what a flagged vehicle does *not* lose: nothing refuses or deprioritises its
        requests. The flag helps the nodes it disputed with; it does not punish the vehicle.
        """
        if not receipt.disputed or not self.vehicle_flagged(receipt.vehicle_id):
            return False
        # ...but not for a node that is itself flagged. Two flagged parties disputing tells us
        # nothing, and resolving in favour of a known-bad node would be the worst of both.
        return not self.node_flagged(receipt.node_id)

    def summary(self) -> Dict[str, float]:
        total = sum(r.interactions for r in self.nodes.values())
        disputes = sum(r.disputes for r in self.nodes.values())
        return {
            "dispute_rate": disputes / total if total else 0.0,
            "flagged_nodes": sum(1 for r in self.nodes.values() if r.flagged),
            "flagged_vehicles": sum(1 for r in self.vehicles.values() if r.flagged),
        }
