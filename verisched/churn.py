"""Node population with Poisson arrivals and exponential dwell (D-11).

Steady state of an M/M/inf system is lambda/mu, so the arrival rate is derived from the target
population rather than set independently. Dwell is sampled at arrival, which is equivalent to
memoryless departures and has the useful side effect of giving the environment a ground-truth
departure time to predict contact windows against.

This model is for sweeping churn as one scalar. It is not realistic mobility: there is no
platooning, no signal-phase correlation and no rush-hour non-stationarity here, and each of
those changes the correlation structure of the candidate set. SUMO replay validates against
that; see D-11.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

from verisched.attackers import make_profile
from verisched.config import SimConfig
from verisched.nodes import ComputeNode
from verisched.util import poisson


class NodePopulation:
    def __init__(self, cfg: SimConfig, rng: random.Random, zone_id: int = 0) -> None:
        self.cfg = cfg
        self.zone_id = zone_id
        self.rng = rng
        """The CHURN stream only (D-15). Nothing else may draw from it, or a sweep over
        any other subsystem would reshuffle the node population."""
        self.active: Dict[str, ComputeNode] = {}
        self._next_id = 0
        self.arrivals = 0
        self.departures = 0
        self.population_samples: List[int] = []
        self.returning: List[ComputeNode] = []
        """Helpers from a previous session that may come back (Step 2 carry-over). Shared by
        every zone's population, so a returner turns up in any one of them."""
        self.arrival_log: List[tuple] = []
        """Fresh spawns only: (node_id, arrival_time, is_malicious) in order. Used to assert
        that an unrelated parameter sweep leaves the churn sequence untouched."""

        self.adoptions = 0
        self.adoption_log: List[tuple] = []
        """Relocations into this zone. Kept apart from arrivals because an adoption is not a
        draw from the churn process - counting them together would make the arrival rate look
        like it depended on how often nodes move."""

    # -- lifecycle ---------------------------------------------------------------------------

    def seed_initial(self, now: float) -> List[ComputeNode]:
        """Static RSU-attached servers plus a steady-state draw of mobile nodes."""
        created = [self._spawn(now, static=True) for _ in range(self.cfg.churn.n_static_nodes)]
        created += [self._spawn(now) for _ in range(self.cfg.churn.target_population)]
        return created

    def step(self, now: float, dt: float) -> Tuple[List[ComputeNode], List[ComputeNode]]:
        churn = self.cfg.churn
        departed = [n for n in self.active.values() if not n.static and n.departure_time <= now]
        for node in departed:
            del self.active[node.node_id]
            self.departures += 1

        arrived = [self._spawn(now) for _ in range(poisson(self.rng, churn.arrival_rate * dt))]
        self.population_samples.append(len(self.active))
        return arrived, departed

    def _spawn(self, now: float, static: bool = False) -> ComputeNode:
        cfg, rng = self.cfg, self.rng
        churn = cfg.churn
        # Namespaced by the zone that created it. Per-zone counters alone collide: zone 0's
        # fog-00002 and zone 1's fog-00002 are different nodes, and under a shared ledger they
        # would silently share one trust record. The id encodes the ORIGIN zone and never
        # changes, so it still survives a move (D-20).
        if (not static and self.returning and cfg.churn.returning_share > 0.0
                and rng.random() < cfg.churn.returning_share):
            return self._spawn_returning(now)
        node_id = f"{'rsu' if static else 'fog'}-z{self.zone_id}-{self._next_id:05d}"
        self._next_id += 1

        malicious = (not static) and rng.random() < churn.attacker_fraction
        # Drawn whether or not it is used, so sweeping the hop fraction cannot shift the
        # churn stream (D-15).
        hop_roll = rng.random()
        hops = hop_roll < cfg.attack.zone_hopping_fraction
        lo, hi = churn.static_cpu_ghz_range if static else churn.cpu_ghz_range
        node = ComputeNode(
            node_id=node_id,
            operator_id=self._operator(rng.randrange(churn.n_operators), malicious),
            arrival_time=now,
            departure_time=math.inf if static else now + rng.expovariate(churn.churn_rate),
            cpu_ghz=rng.uniform(lo, hi),
            bandwidth_mbps=rng.uniform(*churn.bandwidth_mbps_range),
            distance_m=rng.uniform(*churn.distance_m_range) * (0.4 if static else 1.0),
            profile=make_profile(self._attack_type(rng) if malicious else cfg.attack, malicious,
                                 hops=hops),
            static=static,
        )
        node.queue_free_at = now
        node.zone_id = self.zone_id
        node.first_seen_at = now
        node.visited_zones.add(self.zone_id)
        self.active[node_id] = node
        self.arrivals += 1
        self.arrival_log.append((node_id, now, node.is_malicious))
        return node

    def _spawn_returning(self, now: float) -> ComputeNode:
        """A helper from a previous session comes back: same machine, same behaviour, and the
        record it earned there (Step 2 carry-over)."""
        rng = self.rng
        old = self.returning.pop(rng.randrange(len(self.returning)))
        node = ComputeNode(
            node_id=old.node_id,
            operator_id=old.operator_id,
            arrival_time=now,
            departure_time=now + rng.expovariate(self.cfg.churn.churn_rate),
            cpu_ghz=old.cpu_ghz,
            bandwidth_mbps=old.bandwidth_mbps,
            distance_m=old.distance_m,
            profile=old.profile,
            carried=old.carried,
        )
        node.queue_free_at = now
        node.zone_id = self.zone_id
        node.first_seen_at = now
        node.visited_zones.add(self.zone_id)
        self.active[node.node_id] = node
        self.arrivals += 1
        self.arrival_log.append((node.node_id, now, node.is_malicious))
        return node

    def _attack_type(self, rng: random.Random):
        # Drawn only when a mix is set, so single-type runs keep their old random streams.
        mix = self.cfg.attack.mix
        return mix[rng.randrange(len(mix))] if mix else self.cfg.attack

    def _operator(self, draw: int, malicious: bool) -> str:
        k = self.cfg.attack.attacker_operators
        return f"op{(draw % k) if (malicious and k > 0) else draw:02d}"

    def rejoin(self, node: ComputeNode, now: float, rng: random.Random) -> ComputeNode:
        """The same machine under a fresh id and the same sponsor (D-42): whitewashing."""
        node.rejoins += 1
        fresh = ComputeNode(
            node_id=f"{node.node_id.split('~')[0]}~{node.rejoins}",
            operator_id=node.operator_id,
            arrival_time=now,
            departure_time=now + rng.expovariate(self.cfg.churn.churn_rate),
            cpu_ghz=node.cpu_ghz,
            bandwidth_mbps=node.bandwidth_mbps,
            distance_m=node.distance_m,
            profile=node.profile,
        )
        fresh.rejoins = node.rejoins
        fresh.honest_until = now + self.cfg.attack.rejoin_honest_s
        fresh.queue_free_at = max(now, node.queue_free_at)
        fresh.zone_id = self.zone_id
        fresh.first_seen_at = now
        fresh.visited_zones.add(self.zone_id)
        self.active.pop(node.node_id, None)
        self.active[fresh.node_id] = fresh
        return fresh

    def adopt(self, node: ComputeNode, now: float, rng: random.Random) -> ComputeNode:
        """Take in a node that has served elsewhere, keeping its identity (D-20).

        A fresh dwell is drawn but the node_id, operator and attacker profile are unchanged -
        that persistence is the whole point, because it is what gives the ledger something to
        port. Its queue is reset: it is arriving, not resuming.

        ``rng`` is supplied by the caller rather than taken from this population's churn
        stream: relocations happen at a rate set by move_probability and by the attacker's hop
        rate, so drawing them from CHURN would make who *arrives* depend on how often nodes
        *move* (D-15).
        """
        node.zone_id = self.zone_id
        node.visited_zones.add(self.zone_id)
        node.visits += 1
        node.arrival_time = now
        node.departure_time = now + rng.expovariate(self.cfg.churn.churn_rate)
        # The backlog travels with it. Resetting the queue on arrival handed a relocating node
        # a free performance wipe, which a frequently-hopping attacker collected over and over
        # - an artefact of the move model, not a property of the attack.
        node.queue_free_at = max(now, node.queue_free_at)
        node.distance_m = rng.uniform(*self.cfg.churn.distance_m_range)
        self.active[node.node_id] = node
        self.adoptions += 1
        self.adoption_log.append((node.node_id, now, node.is_malicious))
        return node

    # -- reporting ---------------------------------------------------------------------------

    @property
    def mean_population(self) -> float:
        if not self.population_samples:
            return 0.0
        return sum(self.population_samples) / len(self.population_samples)

    @property
    def malicious_fraction(self) -> float:
        if not self.active:
            return 0.0
        return sum(1 for n in self.active.values() if n.is_malicious) / len(self.active)
