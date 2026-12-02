"""Vehicles, the road they drive on, and the radio links between them and fog nodes (D-30).

Before D-30 a vehicle was a task source with an id. The brief puts vehicles in the graph with
position, speed and heading, because the thing a scheduler most needs to know about a vehicle
is where it will be when the result comes back - and nothing could represent that.

The road is a ring of RSU zones laid end to end. A vehicle drives through them at constant
speed; a fog node parks somewhere in its zone for the length of its dwell. A link between the
two is direct radio while they are within range and relayed through the RSUs over the wired
backhaul once they are not. So a node the vehicle is driving away from is fast now and slow by
the time the result returns, and a node ahead of it is the reverse. That is the relationship
the graph encoder is there to learn.

Kinematics are deterministic between steps, which is what lets the environment compute when a
result will arrive at the moment it assigns the task. The scheduler sees the vehicle's current
position, speed and heading - which a real vehicle reports - and nothing about the future.

With ``VehicleConfig.mobile`` off, every vehicle is parked at its home RSU and every link takes
the node's fixed RSU latency, reproducing the pre-D-30 world exactly.
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from verisched.config import SimConfig

_BASE_LATENCY_S = 0.002
_LATENCY_PER_M = 2e-5
"""The same distance-to-latency rule the node model always used for its RSU link, so the
magnitude of link delay does not change when positions start to matter - only its shape."""


def car_operator(vehicle_id: str, n_operators: int) -> str:
    """The operator whose fleet a car belongs to (Step 2). A hash of its id, so it takes no
    random draw and a car keeps it for life."""
    return f"op{zlib.crc32(vehicle_id.encode()) % n_operators:02d}"


@dataclass(frozen=True)
class VehicleLink:
    """Everything about one vehicle-to-node connection that a scheduler may see.

    These are the brief's edge features: latency, bandwidth, distance and connection time.
    ``connection_s`` is how long the current path lasts; it is the lesser of how long the
    vehicle stays in radio range and how long the node is predicted to stay at all.
    """

    latency_s: float
    bandwidth_mbps: float
    distance_m: float
    connection_s: float
    direct: bool
    """True over direct radio, False when relayed through the RSUs."""


@dataclass
class Vehicle:
    vehicle_id: str
    home_zone: int
    x_m: float
    speed_mps: float
    heading: int
    """+1 or -1 around the ring."""

    inflight: int = 0
    """Tasks this vehicle currently has out. The brief's TaskLoad."""


class Road:
    """Geometry of the road. Pure functions of position; holds no state.

    A ring by default. Replaying a trace (D-39) makes it a straight stretch with two ends:
    positions are clamped instead of wrapped, and the end zones have no neighbour beyond them.
    """

    def __init__(self, cfg: SimConfig) -> None:
        self.n_zones = max(1, cfg.zones.n_zones)
        self.zone_length = cfg.zones.zone_length_m
        self.length = self.n_zones * self.zone_length
        self.backhaul = cfg.zones.backhaul_s_per_hop
        self.range = cfg.vehicles.v2v_range_m
        self.ring = not cfg.vehicles.trace_file

    def wrap(self, x: float) -> float:
        if self.ring:
            return x % self.length
        return min(max(x, 0.0), self.length - 1e-6)

    def zone_of(self, x: float) -> int:
        return int(self.wrap(x) // self.zone_length) % self.n_zones

    def rsu_x(self, zone: int) -> float:
        return zone * self.zone_length + self.zone_length / 2.0

    def offset(self, a: float, b: float) -> float:
        """Signed shortest distance from a to b (around the ring, if it is one)."""
        if not self.ring:
            return b - a
        d = (b - a) % self.length
        return d - self.length if d > self.length / 2.0 else d

    def hops(self, za: int, zb: int) -> int:
        d = abs(za - zb) % self.n_zones
        return d if not self.ring else min(d, self.n_zones - d)

    def neighbour(self, zone: int, heading: int) -> int:
        """The zone ahead. At either end of a straight stretch there is none: the zone itself."""
        step = 1 if heading >= 0 else -1
        if not self.ring:
            return min(max(zone + step, 0), self.n_zones - 1)
        return (zone + step) % self.n_zones

    def has_neighbour(self, zone: int, heading: int) -> bool:
        return self.n_zones > 1 and self.neighbour(zone, heading) != zone

    def time_in_zone(self, v: Vehicle) -> float:
        """Seconds until the vehicle crosses into the next zone."""
        if v.speed_mps <= 0.0 or self.n_zones == 1:
            return math.inf
        pos = self.wrap(v.x_m) - self.zone_of(v.x_m) * self.zone_length
        remaining = (self.zone_length - pos) if v.heading > 0 else pos
        return remaining / v.speed_mps

    def position_at(self, v: Vehicle, now: float, then: float) -> float:
        return self.wrap(v.x_m + v.heading * v.speed_mps * max(0.0, then - now))


class Fleet:
    """Every vehicle on the road. Built once per run from the VEHICLE_MOTION stream.

    With a trace (D-39) the vehicles are the connected cars SUMO recorded on the stretch at
    this moment. A car that drives off the end stops asking for work; it is kept, frozen where
    it left, only so that results already on their way to it can be looked up.
    """

    def __init__(self, cfg: SimConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.road = Road(cfg)
        self.mobile = cfg.vehicles.mobile
        self.vehicles: Dict[str, Vehicle] = {}
        self.departed: Dict[str, Vehicle] = {}
        self.arrived: List[Vehicle] = []
        """Cars that entered since the environment last read and cleared it."""
        self.trace = None
        if cfg.vehicles.trace_file:
            from verisched import traces
            self.trace = traces.load(cfg.vehicles.trace_file)
            self._t0 = traces.window_start(cfg.vehicles.trace_window_s, cfg.horizon_s, rng)
            self._elapsed = 0.0
            self._seed = cfg.seed
            self._sync()
            return
        lo, hi = cfg.vehicles.speed_mps_range
        for zone in range(self.road.n_zones):
            for i in range(cfg.tasks.n_vehicles):
                vid = f"z{zone}v{i:03d}"
                # Drawn in a fixed order whether or not mobility is on, so the stream is
                # consumed identically in both worlds.
                offset = rng.uniform(0.0, self.road.zone_length)
                speed = rng.uniform(lo, hi)
                heading = 1 if rng.random() < 0.5 else -1
                if self.mobile:
                    x = zone * self.road.zone_length + offset
                else:
                    x, speed = self.road.rsu_x(zone), 0.0
                self.vehicles[vid] = Vehicle(vid, zone, x, speed, heading)

    def step(self, dt: float) -> None:
        if self.trace is not None:
            self._elapsed += dt
            self._sync()
            return
        if not self.mobile:
            return
        for v in self.vehicles.values():
            v.x_m = self.road.wrap(v.x_m + v.heading * v.speed_mps * dt)

    def _sync(self) -> None:
        """Move every car to where the trace has it now, between whole recorded seconds."""
        from verisched.traces import takes_part
        t = self._t0 + self._elapsed
        second = int(t + 1e-6)          # 50 steps of 0.1 s sum to 4.999...
        frac = max(0.0, t - second)
        seen = set()
        for s in self.trace.at(second):
            vid = f"s{s.vehicle_id}"
            if not takes_part(s.vehicle_id, self._seed, self.cfg.vehicles.trace_penetration):
                continue
            seen.add(vid)
            x = self.road.wrap(s.x_m + s.heading * s.speed_mps * frac)
            v = self.vehicles.get(vid)
            if v is None:
                v = self.departed.pop(vid, None) or Vehicle(vid, self.road.zone_of(x), x, 0.0,
                                                           s.heading)
                self.vehicles[vid] = v
                self.arrived.append(v)
            v.x_m, v.speed_mps, v.heading = x, s.speed_mps, s.heading
        for vid in [vid for vid in self.vehicles if vid not in seen]:
            self.departed[vid] = self.vehicles.pop(vid)

    def get(self, vehicle_id: str) -> Optional[Vehicle]:
        v = self.vehicles.get(vehicle_id)
        return v if v is not None else self.departed.get(vehicle_id)

    def zone_of(self, vehicle_id: str, default: int = 0) -> int:
        v = self.get(vehicle_id)
        return default if v is None else self.road.zone_of(v.x_m)

    def in_zone(self, zone: int) -> List[Vehicle]:
        return [v for v in self.vehicles.values() if self.road.zone_of(v.x_m) == zone]


class LinkModel:
    """Latency, bandwidth and connection time between a vehicle and a compute node."""

    def __init__(self, cfg: SimConfig, road: Road) -> None:
        self.cfg = cfg
        self.road = road
        self.mobile = cfg.vehicles.mobile

    def link(self, v: Optional[Vehicle], node, now: float, at: Optional[float] = None,
             node_contact_s: float = math.inf) -> VehicleLink:
        """The link as it will be at time ``at`` (default now).

        ``node_contact_s`` is the scheduler's *prediction* of how long the node stays; the
        environment passes the true value when it computes physics, and the noisy one when it
        builds what a scheduler sees.
        """
        if v is None or not self.mobile:
            # Pre-D-30: one fixed RSU link per node, the same for every vehicle.
            return VehicleLink(node.link_latency_s, node.bandwidth_mbps, node.distance_m,
                               node_contact_s, True)
        road = self.road
        at = now if at is None else at
        vx = road.position_at(v, now, at)
        vzone = road.zone_of(vx)
        nzone = node.zone_id
        to_own_rsu = _BASE_LATENCY_S + abs(road.offset(vx, road.rsu_x(vzone))) * _LATENCY_PER_M
        backhaul = road.hops(vzone, nzone) * road.backhaul

        if node.static:
            # An RSU-attached server is reached through the vehicle's RSU and, if the vehicle
            # has moved on, over the backhaul. Never out of reach while the ring is connected.
            latency = to_own_rsu + backhaul + 0.001
            return VehicleLink(latency, node.bandwidth_mbps,
                               abs(road.offset(vx, node.x_m)), node_contact_s, False)

        dist = abs(road.offset(vx, node.x_m))
        if dist <= road.range:
            latency = _BASE_LATENCY_S + dist * _LATENCY_PER_M
            bandwidth = node.bandwidth_mbps * max(0.3, 1.0 - dist / road.range)
            # How long before the vehicle drives out of range of this (parked) node.
            ahead = road.offset(vx, node.x_m) * v.heading
            leaves = (ahead + road.range) / v.speed_mps if v.speed_mps > 0 else math.inf
            return VehicleLink(latency, bandwidth, dist, min(max(0.0, leaves), node_contact_s),
                               True)
        node_to_rsu = _BASE_LATENCY_S + abs(road.offset(node.x_m, road.rsu_x(nzone))) * _LATENCY_PER_M
        latency = to_own_rsu + backhaul + node_to_rsu
        return VehicleLink(latency, min(node.bandwidth_mbps, 80.0), dist, node_contact_s, False)


# -- tensors for the graph encoder ---------------------------------------------------------

VEHICLE_FEATURES = 7
"""position in zone, speed, heading, time left in zone, task load, deadline, is-requester."""

EDGE_FEATURES = 6
"""latency, bandwidth, distance, connection time, direct-radio flag, currently-serving flag."""

RSU_FEATURES = 8
"""is-own-zone, is-transfer-target, nodes, trusted share, claimed queue, backlog, vehicles,
backhaul latency to reach it. Everything an RSU can observe or be told by a peer (D-35)."""

EDGE_IN_RANGE = 4
"""Index of the direct-radio flag. The encoder uses it as the attention mask for which fog
nodes a vehicle can actually hear."""


def vehicle_row(road: Road, v: Vehicle, requester: bool, deadline_s: float) -> List[float]:
    pos = (road.wrap(v.x_m) - road.zone_of(v.x_m) * road.zone_length) / road.zone_length
    tiz = road.time_in_zone(v)
    return [
        pos,
        v.speed_mps / 25.0,
        float(v.heading),
        min(tiz, 30.0) / 30.0,
        min(v.inflight, 5) / 5.0,
        deadline_s * 10.0 if requester else 0.0,
        1.0 if requester else 0.0,
    ]


def edge_row(link: VehicleLink, serving: bool) -> List[float]:
    return [
        min(link.latency_s, 0.05) * 100.0,
        link.bandwidth_mbps / 100.0,
        min(link.distance_m, 800.0) / 400.0,
        min(link.connection_s, 10.0) / 10.0,
        1.0 if link.direct else 0.0,
        1.0 if serving else 0.0,
    ]


def graph_arrays(links: LinkModel, vehicles: Sequence[Vehicle], nodes: Sequence,
                 contact_s: Sequence[float], serving: Dict[str, set], now: float,
                 requester_deadline: float, pad_to: int = 0) -> tuple:
    """(vehicle features [m, V], edge features [m, n, E]) for one decision.

    ``vehicles[0]`` is the requester by convention. ``serving`` maps vehicle id to the node ids
    currently holding one of its tasks, which is how the encoder sees contention.

    Vectorised: the scalar ``LinkModel.link`` is the reference, and a test holds the two equal.
    Built once per decision for every vehicle-node pair, which in Python loops was 2.3 million
    link evaluations per 45-second episode - the largest single cost in training.

    ``pad_to`` appends empty vehicle rows whose edges are all out of radio range, so the
    attention mask ignores them. Padding every decision to one width is what lets training batch
    decisions by candidate count alone.
    """
    road = links.road
    m, n = len(vehicles), len(nodes)
    rows = m if pad_to <= m else pad_to
    vfeat = np.zeros((rows, VEHICLE_FEATURES), dtype=np.float32)
    for i, v in enumerate(vehicles):
        vfeat[i] = vehicle_row(road, v, i == 0, requester_deadline)
    edges = np.zeros((rows, n, EDGE_FEATURES), dtype=np.float32)
    if n == 0 or m == 0:
        return vfeat, edges

    contact = np.asarray(contact_s, dtype=np.float64)
    bw = np.array([nd.bandwidth_mbps for nd in nodes], dtype=np.float64)
    serve = np.array([[nd.node_id in serving.get(v.vehicle_id, ()) for nd in nodes]
                      for v in vehicles], dtype=np.float32)

    if not links.mobile:
        latency = np.broadcast_to(np.array([nd.link_latency_s for nd in nodes]), (m, n))
        bandwidth = np.broadcast_to(bw, (m, n))
        dist = np.broadcast_to(np.array([nd.distance_m for nd in nodes]), (m, n))
        conn = np.broadcast_to(contact, (m, n))
        direct = np.ones((m, n))
    else:
        L, Lz, R = road.length, road.zone_length, road.range
        vx = np.array([road.wrap(v.x_m) for v in vehicles])
        speed = np.array([v.speed_mps for v in vehicles])
        heading = np.array([float(v.heading) for v in vehicles])
        nx = np.array([nd.x_m for nd in nodes])
        static = np.array([bool(nd.static) for nd in nodes])
        nzone = np.array([nd.zone_id for nd in nodes])

        def offset(a, b):
            if not road.ring:
                return b - a
            d = np.mod(b - a, L)
            return np.where(d > L / 2.0, d - L, d)

        vzone = (np.floor(vx / Lz).astype(int)) % road.n_zones
        to_own = _BASE_LATENCY_S + np.abs(offset(vx, vzone * Lz + Lz / 2.0)) * _LATENCY_PER_M
        hop = np.abs(vzone[:, None] - nzone[None, :]) % road.n_zones
        if road.ring:
            hop = np.minimum(hop, road.n_zones - hop)
        backhaul = hop * road.backhaul
        off = offset(vx[:, None], nx[None, :])
        dist = np.abs(off)
        in_range = (dist <= R) & ~static[None, :]
        node_to_rsu = _BASE_LATENCY_S + np.abs(offset(nx, nzone * Lz + Lz / 2.0)) * _LATENCY_PER_M

        relayed = to_own[:, None] + backhaul + node_to_rsu[None, :]
        via_rsu = to_own[:, None] + backhaul + 0.001
        latency = np.where(static[None, :], via_rsu,
                           np.where(in_range, _BASE_LATENCY_S + dist * _LATENCY_PER_M, relayed))
        bandwidth = np.where(static[None, :], bw[None, :],
                             np.where(in_range, bw[None, :] * np.maximum(0.3, 1.0 - dist / R),
                                      np.minimum(bw[None, :], 80.0)))
        with np.errstate(divide="ignore", invalid="ignore"):
            leaves = np.where(speed[:, None] > 0,
                              (off * heading[:, None] + R) / speed[:, None], np.inf)
        conn = np.where(in_range, np.minimum(np.maximum(0.0, leaves), contact[None, :]),
                        contact[None, :])
        direct = in_range.astype(np.float64)

    edges[:m, :, 0] = np.minimum(latency, 0.05) * 100.0
    edges[:m, :, 1] = bandwidth / 100.0
    edges[:m, :, 2] = np.minimum(dist, 800.0) / 400.0
    edges[:m, :, 3] = np.minimum(conn, 10.0) / 10.0
    edges[:m, :, 4] = direct
    edges[:m, :, 5] = serve
    return vfeat, edges
