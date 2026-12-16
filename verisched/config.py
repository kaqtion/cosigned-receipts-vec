"""Configuration for the VeriSched-VEC simulator.

Everything the experiments sweep lives here as a frozen dataclass field, so a run is fully
described by one ``SimConfig`` plus a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

from verisched.enums import AttackerKnowledge, Criticality, TrustDim


@dataclass(frozen=True)
class TaskClassSpec:
    """Per-criticality task parameters, including how trust is weighted for this class."""

    share: float
    """Fraction of generated tasks in this class."""

    deadline_s: float
    compute_mcycles: float
    input_mb: float
    result_mb: float

    trust_weights: Mapping[TrustDim, float]
    """w_k in T_{i,k} = sum_d w_k^d T_i^d. Fixed by policy, not learned, so it stays auditable."""

    trust_floor: float
    """tau_k. A node below this is never eligible for this class (see D-06)."""

    reward_weights: Mapping[str, float]
    """Realised-outcome reward weights for this class (see D-04)."""

    memory_mb: float = 0.0
    """Working memory a task of this class needs on the node that runs it (D-32)."""


def _default_classes() -> Mapping[Criticality, TaskClassSpec]:
    return {
        Criticality.SAFETY_CRITICAL: TaskClassSpec(
            share=0.25,
            deadline_s=0.040,
            compute_mcycles=30.0,
            # A collision-risk estimate is a small tensor, not a frame dump. Sizes are chosen
            # so the 40 ms budget is tight but reachable: ~12 ms transfer + ~12 ms link +
            # ~12 ms compute on a mid-range node. A distant or loaded node misses.
            input_mb=0.05,
            result_mb=0.01,
            # A collision warning cannot tolerate a wrong answer or a late one.
            trust_weights={
                TrustDim.CORRECTNESS: 0.35,
                TrustDim.TIMELINESS: 0.30,
                TrustDim.HONESTY: 0.20,
                TrustDim.AVAILABILITY: 0.15,
            },
            trust_floor=0.60,
            memory_mb=64.0,
            reward_weights={
                "response": 1.0,
                "energy": 0.1,
                "deadline_miss": 8.0,
                "drop": 20.0,
                "wrong": 25.0,
                "migration": 1.0,
                "load_imbalance": 0.5,
                "done": 2.0,
            },
        ),
        Criticality.EFFICIENCY: TaskClassSpec(
            share=0.35,
            deadline_s=0.200,
            compute_mcycles=80.0,
            input_mb=0.5,
            result_mb=0.1,
            # An HD-map update tolerates delay but not wrong data.
            trust_weights={
                TrustDim.CORRECTNESS: 0.45,
                TrustDim.TIMELINESS: 0.15,
                TrustDim.HONESTY: 0.20,
                TrustDim.AVAILABILITY: 0.20,
            },
            trust_floor=0.35,
            memory_mb=256.0,
            reward_weights={
                "response": 0.5,
                "energy": 0.4,
                "deadline_miss": 2.0,
                "drop": 6.0,
                "wrong": 10.0,
                "migration": 0.6,
                "load_imbalance": 0.3,
                "done": 1.0,
            },
        ),
        Criticality.BEST_EFFORT: TaskClassSpec(
            share=0.40,
            deadline_s=1.000,
            compute_mcycles=150.0,
            input_mb=1.5,
            result_mb=0.3,
            trust_weights={
                TrustDim.CORRECTNESS: 0.25,
                TrustDim.TIMELINESS: 0.25,
                TrustDim.HONESTY: 0.25,
                TrustDim.AVAILABILITY: 0.25,
            },
            trust_floor=0.0,
            memory_mb=512.0,
            # Best-effort traffic is where probation exploration is paid for (D-07).
            reward_weights={
                "response": 0.2,
                "energy": 1.0,
                "deadline_miss": 0.5,
                "drop": 2.0,
                "wrong": 3.0,
                "migration": 0.3,
                "load_imbalance": 0.2,
                "done": 1.0,
            },
        ),
    }


@dataclass(frozen=True)
class ChurnConfig:
    """Poisson arrivals, exponential dwell (D-11).

    Steady-state population of an M/M/inf queue is lambda/mu, so arrival rate is derived from
    the target population rather than set independently: lambda = target_population * churn_rate.
    """

    target_population: int = 20
    churn_rate: float = 0.05
    """mu: departures per node per second. Mean dwell time is 1 / churn_rate."""

    n_static_nodes: int = 2
    """RSU-attached edge servers. Present for the whole run, never churn."""

    n_operators: int = 6
    """Sponsoring operators (D-05). Identity anchor is the operator, not the node id."""

    attacker_fraction: float = 0.25

    returning_share: float = 0.0
    """Carry-over (Step 2): the chance that a helper joining is one from a previous session,
    with its identity, behaviour and ledger record. Needs ``NodePopulation.returning`` filled
    by the experiment; 0, or an empty pool, draws nothing and changes nothing."""

    cpu_ghz_range: tuple[float, float] = (1.2, 4.0)
    static_cpu_ghz_range: tuple[float, float] = (3.0, 4.5)
    bandwidth_mbps_range: tuple[float, float] = (20.0, 100.0)
    distance_m_range: tuple[float, float] = (30.0, 400.0)

    contact_prediction_noise: float = 0.25
    """Relative sigma on predicted remaining contact time. The scheduler never sees the truth."""

    @property
    def arrival_rate(self) -> float:
        return self.target_population * self.churn_rate

    @property
    def mean_dwell_s(self) -> float:
        return 1.0 / self.churn_rate


@dataclass(frozen=True)
class ZoneConfig:
    """Multiple RSU coverage areas, and what happens when a node leaves one (D-20)."""

    n_zones: int = 3

    move_probability: float = 0.5
    """On leaving a zone, the chance a node re-enters a different one under the same identity
    rather than exiting. Sets the re-encounter fraction in expectation only - the achieved
    fraction is measured and reported per run."""

    trust_mode: str = "shared"
    """``shared``: every zone reads and writes one ledger, so a node arrives with its record.
    ``local``: each zone keeps a private trust store fed only by the tasks it scheduled, which
    is what agent-local reputation actually means. The ablation is this one substitution."""

    handoff_in_flight: bool = True
    """A task survives its node changing zone, and is settled by whichever zone the node is in
    when it finishes. Under agent-local trust the assigning zone then never learns the outcome
    of work it scheduled, which is a concrete cost of not sharing."""

    zone_length_m: float = 400.0
    """Length of road each RSU covers. The zones sit end to end on a ring road, so a vehicle
    driving out of one zone enters its neighbour and the fleet never drains away (D-30)."""

    backhaul_s_per_hop: float = 0.004
    """Wired RSU-to-RSU latency per zone crossed. What it costs to reach a node the vehicle is
    no longer in radio range of, and what a transfer to a neighbouring agent pays."""


@dataclass(frozen=True)
class MigrationConfig:
    """Dynamic rescheduling (D-31): when a running task is moved, and why.

    The brief: "if a vehicle moves away or a selected node becomes overloaded or suspicious,
    the agents will dynamically reschedule the task." Each of those is a trigger here, and each
    is something an RSU can actually observe - nothing reads ground truth:

      * the node left coverage (the RSU lost it);
      * the node's attested trust fell below the task's floor while the task was out;
      * the node is overdue - no result by ``overdue_factor`` times its own promise, which is
        how "overloaded" looks from outside, and also how a dropped task looks;
      * the vehicle drove into another zone before the node had started the work.

    A rescheduled task is re-decided by the agent of whatever zone the vehicle is in by then,
    through the same policy and the same eligibility gate as a fresh task.
    """

    enabled: bool = True
    on_node_departure: bool = True
    on_distrust: bool = True
    on_overdue: bool = True
    on_vehicle_moved: bool = True

    overdue_factor: float = 2.5
    """Promise overrun that counts as overdue. First set to 1.5 - where honesty evidence
    bottoms out - and measured as harmful: 5,300 migrations in 45 s and best-effort misses up
    from 43% to 70%, because it fired on tasks that would have come back, only late, and a
    restart costs a fresh upload. At 2.5 honest nodes rarely trip it and liars and droppers
    still do."""

    max_migrations: int = 2
    min_remaining_fraction: float = 0.5
    """Do not migrate with less than this fraction of the deadline left: re-running the task
    elsewhere cannot finish in time, so moving it only adds cost. Raised from 0.25 with the
    overdue factor, for the same reason."""

    transfer_enabled: bool = True
    """Let an agent hand a new task to the neighbouring zone the vehicle is heading into, the
    brief's fourth action. At most once per task, so tasks cannot ping-pong between zones."""


@dataclass(frozen=True)
class DisputeConfig:
    """When a one-sided receipt is scored against nobody, and when the silence itself is
    evidence about the silent party (D-12)."""

    cosigner_not_car_operator: bool = False
    """Rule R2 (review check (a), docs/review-dec-checks.md): the co-signer must differ from the
    car's operator as well as the helper's. A receipt whose co-signing RSU belongs to the car's
    operator is not scored at all. Off is the strict rule as run in Stage 2 and A3."""

    relay_check: bool = False
    """Relay check (supervisor review, 7 Dec; docs/review-dec-checks.md, "Runs of 7 Dec"): every result
    returns through the local RSU, so when the RSU relayed no result and the car did not sign, the
    helper's signed delivery claim is false. The receipt then counts as an undelivered job against the
    helper instead of becoming a dispute. A car's denial of a result the RSU did relay stays a dispute.
    Off reproduces every earlier run."""

    clock_skew_s: float = 0.0
    """Clock-skew check (docs/review-dec-checks.md, "Runs of 3 Dec"): every car and helper signs
    times with its own clock, offset by a fixed amount in [-clock_skew_s, +clock_skew_s] drawn
    from a hash of its id (no random draw, so the rest of the run stays paired). 0 = synchronised."""

    timestamp_tolerance_s: float = 0.01
    """A vehicle's delivery time more than this after the node's own signed completion claim
    turns the receipt into a dispute that scores nobody (D-33). Honest parties agree to the
    tick, so this never fires between them; it is the defence against bad-mouthing by timestamp.
    Set to infinity to restore the pre-D-33 rule that a vehicle's signature always wins."""

    verifier_selection: str = "max_trust"
    """How a spot-check verifier is chosen (D-33). ``max_trust`` - the original rule - hands the
    role to the most trusted node in the zone; ``random`` draws from nodes with a record, never
    from the subject's own operator.

    ``random`` was built as the defence against a colluding ring and measured as the opposite.
    A ring that corrupts results cannot also be the most trusted node, so under ``max_trust`` it
    got zero cover-ups; drawn at random, a ring member verifies at the ring's population share,
    and cover-ups rose from 0 to 61 per minute [+16, +105] while wrong safety-critical results
    rose from 0.39% to 1.18%. The original rule is collusion-resistant by construction, and
    stays the default."""

    verifiers: int = 2
    """Independent verifiers per spot-check. With two, a corrupted result passes only if both
    are in the ring, so collusion succeeds at roughly the ring's share squared. One before
    D-40: with the faster ledger a ring member can briefly be the most trusted node, and one
    verifier let 0.3 cover-ups per run through (0 in 20 seeds with two)."""

    pair_evidence_cap: int = 0
    """Most positive observations one vehicle may contribute to one node's trust per
    ``pair_window_s`` (0 = unlimited). The defence against ballot-stuffing: a colluding
    vehicle can vouch, but only so often (D-33). Negative evidence is never capped."""

    pair_window_s: float = 60.0

    attestation: str = "remote"
    """Who co-signs a receipt (Step 2, colluding witness). The RSU of the area where the job ran
    relays the result, so it sees whether one came back; a peer RSU elsewhere only signs what it
    is sent.
      remote  the local RSU, unless it belongs to the helper's operator; then a peer RSU of
              another operator elsewhere (the design so far: no receipt is ever unsigned)
      local   the local RSU only if it belongs to another operator; otherwise the receipt goes
              unsigned and earns no trust
      off     the local RSU always, even the helper's own operator's (the rule switched off)"""

    unsigned: str = "drop"
    """What an unsigned receipt (strict rule, no independent RSU on the spot) is worth (Step 2).
      drop      nothing
      failures  bad news only: the car's account of a missed, late or wrong job counts against
                the helper, good news counts for nothing. A colluding operator only ever fakes
                success, so this lets no fake in; the helper's own operator's RSU cannot settle a
                dispute in the helper's favour, and the timestamp tolerance (D-33) still turns a
                car's false late signature into a dispute that scores nobody."""

    path_enabled: bool = True
    """Whether a one-sided receipt scores nobody. False restores the v1 rule where silence
    convicts, which is the control that shows what withholding vehicles cost honest nodes."""

    detector_enabled: bool = False
    """Whether coverage flagging gates eligibility. Independent of ``path_enabled`` because
    exposure results are otherwise unattributable: with both on, a fog node is excluded by
    trust *and* by the detector and there is no way to say which did the work (D-16).

    **Defaults off.** Measured, it adds 0-0.2 points of exposure reduction over the trust gate
    alone and ~0.003 of honest availability under withholding vehicles (D-18). It is carried as
    a switchable arm rather than as part of the system, and is a candidate for deletion if
    multi-zone does not give it a job."""

    decay_half_life_s: float = 60.0
    """Dispute evidence decays on this half-life so the detector's memory matches trust's
    evidence-age decay. Cumulative counters would give the detector a strictly longer memory
    than the trust update beside it, leaving an unlucky honest party pinned near threshold."""

    mass_floor: float = 0.01
    """Counterparties whose decayed mass falls below this are dropped, so they leave the
    coverage denominator instead of lingering at zero."""

    min_interactions: float = 8.0
    """No party is flagged on a handful of interactions. Sets the detector's sample cost, and
    therefore how long a contesting dropper survives."""

    min_counterparties: int = 3
    """An honest node that serves one selfish vehicle accumulates disputes with exactly one
    counterparty and is never flagged, however high its rate goes."""

    rate_threshold: float = 0.25

    coverage_threshold: float = 0.5
    """The real discriminator: the fraction of distinct counterparties a party has disputed
    with. An adversary disputes with nearly everyone it touches; a bystander disputes only with
    the adversarial minority it happens to meet. Dispute *rate* alone is symmetric between the
    two populations and convicts bystanders — see the module docstring in disputes.py."""

    urgent_detector: bool = True
    """Count disputes on safety-critical receipts separately and bar a node whose urgent work
    is disputed across many vehicles from further urgent work (D-40). The general detector
    misses a careful attacker because it disputes only on the class it attacks, so its
    all-class coverage stays low (D-36); over urgent receipts alone it disputes with most of
    the vehicles it serves. Honest vehicles sign what they receive, so honest nodes collect
    urgent disputes only from selfish vehicles."""

    urgent_min_interactions: float = 3.0
    urgent_rate_threshold: float = 0.25
    urgent_coverage_threshold: float = 0.35

    urgent_sticky: bool = False
    """Once flagged by the urgent detector, stay flagged - like a violation. Without it the
    evidence decays once the node is barred, and it returns to urgent work."""

    max_rounds: int = 3
    """Peeling rounds. Flags are re-derived each epoch excluding already-flagged counterparties,
    so a vehicle whose disputes all involve flagged nodes is exonerated."""


@dataclass(frozen=True)
class VehicleConfig:
    """Requesting vehicles. Honest by assumption in v1; that assumption became load-bearing
    once the vehicle's counter-signature started deciding a node's availability score, so it
    is now a parameter that can be turned up and measured rather than asserted."""

    selfish_fraction: float = 0.0
    """Fraction of vehicles that withhold counter-signatures for work that was delivered."""

    withhold_prob: float = 0.6
    """Per-task probability that a selfish vehicle withholds."""

    mobile: bool = True
    """Vehicles have a position, speed and heading and drive between zones (D-30). Off
    reproduces the pre-D-30 world exactly: every vehicle parked at its home RSU and every link
    taking the node's fixed RSU latency, which is what findings D-01 to D-29 were measured on."""

    speed_mps_range: tuple[float, float] = (8.0, 25.0)
    """Roughly 30-90 km/h. At 400 m zones a vehicle crosses one in 16-50 s - the same order
    as fog-node dwell, which is what makes vehicle mobility matter to scheduling at all."""

    v2v_range_m: float = 300.0
    """Direct radio range between a vehicle and a fog node. Beyond it, traffic is relayed
    through the RSUs over the backhaul."""

    trace_file: str = ""
    """A SUMO trace to replay instead of the ring road (D-39). Empty keeps the ring. With a
    trace the zones lie end to end along a real stretch of road with two ends, and cars enter
    and leave it as they did in SUMO."""

    trace_window_s: tuple[float, float] = (27000.0, 28800.0)
    """SUMO times the run's start is drawn from. ``traces.LUST_TRAIN`` or ``LUST_TEST``."""

    trace_penetration: float = 0.375
    """Share of recorded cars that are connected vehicles asking for work. The LuST stretch
    carries 96 cars on average (58-144) at 07:30-08:30, so 0.375 gives about 36 - as many as
    the ring world's 3 zones x 12 - while keeping the real rise and fall in density."""

    colluding_fraction: float = 0.0
    """Fraction of vehicles in league with the malicious nodes (D-33). When one is served by a
    malicious node that fails, it signs an on-time delivery anyway: ballot-stuffing. The vehicle
    is the only witness to delivery, so nothing in the receipt rules stops this by itself."""

    false_timestamp_prob: float = 0.0
    """Per-task probability that a selfish vehicle signs a delivery it did receive with a late
    timestamp: bad-mouthing an honest node's timeliness rather than its availability (D-33)."""

    false_timestamp_delay_s: float = 0.05

    tx_power_w: float = 0.5
    """Radio transmit power. Offloading costs the vehicle P * upload time (D-32)."""

    kappa: float = 1e-27
    """Effective switched capacitance for the E = kappa * f^2 * cycles compute-energy model,
    used for the vehicle's own unit and for fog-node batteries alike (D-32)."""


@dataclass(frozen=True)
class TaskConfig:
    n_vehicles: int = 12
    arrival_rate_per_vehicle: float = 4.0
    """Tasks per vehicle per second."""

    classes: Mapping[Criticality, TaskClassSpec] = field(default_factory=_default_classes)

    delivery_timeout_factor: float = 3.0
    """A task with no counter-signature after deadline * this is recorded undelivered (D-01)."""


@dataclass(frozen=True)
class TrustConfig:
    """Trust update parameters (D-03). Decay runs on evidence age, never on absolute time."""

    prior: float = 0.5
    """T_0. Neutral, because an unknown node is neither trusted nor condemned."""

    self_reports: bool = False
    """Receipts plus self-reports (Step 2 ablation): after every job the helper also files its
    own account, which counts as evidence. An honest helper's account matches its receipt; an
    attacker always reports a perfect, on-time delivery. Off is the design: receipts only."""

    model: str = "receipts"
    """receipts  the design: four dimensions from co-signed receipts (D-03)
    beta      reputation baseline (Step 2): Beta reputation (Josang and Ismail, 2002) over the
              car's own rating of each job, 1 for an on-time result and 0 otherwise, the same
              rating in every dimension, so it is one score. Expected value
              (r + 2 T_0) / (r + s + 2) with r, s the forgotten counts of good and bad
              ratings; forgetting at alpha_mass per second. Use through experiments.step2.beta.
    receipt_beta  F2 (27 Nov 2026): the same Beta update per dimension, fed the receipt evidence
              (co-signing, disputes, spot checks unchanged) instead of the car's rating."""

    rating_filter: str = "off"
    """Unfair-rating defence for model "beta" (A3 filtered-Beta baselines, 28 Nov 2026,
    docs/a3-filtered-beta.md). Off is plain Beta, unchanged.
    rsu   review check (h), docs/review-dec-checks.md: strict co-signing applied to ratings. If
          the local RSU belongs to another operator than the helper, a rating that disagrees
          with what it relayed (delivered by the deadline or not) is dropped; otherwise only a
          rating of 0 counts.
    wj    Whitby, Josang and Indulska's quantile filter, applied as each rating arrives: the
          rating counts only if the helper's current reputation lies between the filter_quantile
          and 1 - filter_quantile quantiles of this car's own Beta opinion of that helper (all
          of the car's ratings of it, forgotten at alpha_mass).
    cred  Rater credibility: each car's agreement with the reputation of helpers that have at
          least evidence_weight_k of evidence, kept as a Beta count; ratings from a car whose
          credibility is below credibility_floor do not count."""

    filter_quantile: float = 0.01
    """q of the wj filter."""

    credibility_floor: float = 0.5
    """Credibility below which a car's ratings are ignored (cred filter)."""

    alpha_good: float = 0.02
    """Staleness decay of good standing toward the prior, per second. Fast-ish:
    absence of evidence is not evidence of reliability."""

    alpha_bad: float = 0.0015
    """Staleness decay of bad standing toward the prior, per second. Much slower, so an
    on-off attacker cannot idle its way back to clean."""

    alpha_mass: float = 0.01
    """Decay of evidence mass S, per second. Drives uncertainty back up when unobserved."""

    sigma_hi: float = 0.70
    """sigma_1. Above this an outcome is a clear success."""

    sigma_lo: float = 0.40
    """sigma_2. Below this an outcome is a clear failure. Between the two is the dead band."""

    delta_up: float = 0.06
    """Reward step. Small: trust is slow to earn."""

    delta_down: float = 0.35
    """Penalty step. Large: trust is fast to lose. delta_down >> delta_up is required."""

    gamma_hist: float = 0.15
    """Blend weight toward the decay-weighted history mean T_H."""

    uncertainty_graduation: float = 0.25
    """A node graduates probation when U falls below this (D-07), not on a clock."""

    violation_threshold: float = 0.15
    """Trust below this on any dimension writes a permanent violation record."""

    evidence_weighted: bool = True
    """Renormalise T_{i,k} by how much evidence each dimension actually carries.

    The fixed weights w_k assume every dimension is equally observable. They are not:
    correctness only arrives on spot-checked tasks, so it carries an order of magnitude less
    evidence than the other three while holding the largest safety-critical weight (0.35).
    With this on, each dimension's weight is scaled by its confidence c_d = S_d / (S_d + k)
    and the result renormalised, so a dimension nobody has measured stops diluting the ones
    that have been.

    On by default: this is the one change in D-27/D-28 that measured as an unambiguous win,
    and it replicated on seven seeds never used while developing it. Against the unweighted
    form, on those fresh seeds - safety-critical deadline misses -4.4pp [-6.4, -2.4], honest
    nodes clearing the floor +12.3pp [+10.4, +14.2], on-board fallback -2.8pp [-4.1, -1.4],
    p95 -3.5 ms [-5.4, -1.7], and exposure +0.16pp with an interval spanning zero, so no
    measurable safety cost. Every finding recorded before D-27 was measured with this off.

    Kept switchable because it is the control arm for that comparison, not because the result
    is in doubt.
    """

    class_segmented: bool = False
    """Score each criticality class from that class's own evidence (D-28).

    The brief assumes per-class *weights* are enough to handle an attacker that targets one
    class. They are not, and the reason is structural: the weights are per class but the trust
    dimensions underneath them are one global number per node, so an attacker defecting only on
    safety-critical work banks genuine correctness, timeliness and availability from the other
    three quarters of its traffic and carries that into its safety-critical score. Measured at
    13.5% exposure against 4.3% for an attacker that defects on everything.

    Segmentation divides an already-thin evidence stream by three, so it is only affordable
    alongside something that supplies class-specific evidence - which is what probes (D-27)
    are. The two are designed to be measured together and separately.
    """

    severity_down: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Multiplier on the penalty step for (safety-critical, efficiency, best-effort) evidence,
    capped at a step of 1 (D-36). Left at 1: a 2.5x safety-critical step turns one honest late
    delivery into a permanent ban, and even 1.5x added honest bans without lowering exposure."""

    severity_up: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Multiplier on the reward step by class (D-36, experimental)."""

    implied_correctness: str = "attributable_drop"
    """Score correctness 0 on some safety-critical failures without a spot-check (D-36).
    ``attributable_drop`` (default) - a non-delivery by a node still in coverage, the one failure
    an RSU can pin on the node rather than on mobility: held out, exposure to a silent selective
    attacker -2.5pp [-4.4, -0.6] with no extra honest nodes banned. ``undelivered_or_late`` also
    counts departures and late deliveries - measured as banning 14-22% more honest nodes for no
    exposure gain, and kept only as the rejected arm. ``off`` is the pre-D-36 rule."""

    evidence_weight_k: float = 5.0
    """Confidence half-point: c_d = S_d / (S_d + k). At k=5 a dimension needs 5 pieces of
    evidence to be counted at half weight."""


@dataclass(frozen=True)
class LedgerConfig:
    """Simulated ledger timing (D-02), parameterised from RewardChain's measured Fabric numbers.

    Reads are a memory lookup against a cached mirror; writes settle in seconds. The gap between
    the two is an attack surface, not just a cost, so it is explicit here.
    """

    write_latency_s: float = 0.012
    """Endorsement + submission latency at moderate send rate."""

    block_interval_s: float = 0.5
    """Block timeout. A write is visible in world state at most this long after submission.
    Fabric's own default is 2 s; 0.5 s since D-40 (``SimConfig.pre_d40`` restores 2 s)."""

    cache_refresh_s: float = 0.25
    """How often an agent refreshes its local mirror from world state. 1 s before D-40."""

    max_write_tps: float = 290.0
    """Sustained write throughput. Writes above this queue rather than being dropped."""

    enabled: bool = True
    """False runs the no-trust control: no trust state, no floor, no evidence."""

    backend: str = "sim"
    """``sim``: the in-process simulated ledger. ``fabric``: a real Hyperledger Fabric network,
    reached through fabric/bridge (D-47). The run is then paced to wall-clock time, so commit and
    visibility delays are the network's own rather than modelled."""

    fabric_url: str = "http://127.0.0.1:7700"
    fabric_time_scale: float = 1.0
    """Wall-clock seconds per simulated second under the fabric backend. 0 disables pacing
    (tests only: ledger timing then no longer means anything)."""

    real_signatures: bool = False
    """Sign every receipt with the listed parties' Ed25519 keys and verify them on submission
    (D-43). Off, a signature is a name in ``signers``. Changes no simulated outcome; costs
    about 0.3 ms per receipt."""

    write_mode: str = "epoch_root"
    """``per_task`` writes every commitment, assignment, receipt and trust update on chain.
    ``epoch_root`` keeps them off-chain and writes one Merkle root per epoch (D-13). Per-task
    is retained because it is the v1 design and the comparison is the evidence for the
    decision, not because it is a viable configuration."""

    epoch_s: float = 0.5
    """Aggregation epoch. Defaults to the block interval: batching finer than a block buys
    nothing, since the records could not settle sooner anyway."""

    offchain_retention_s: float = 86400.0
    """How long the off-chain records behind a root are kept hot before archival. The root
    proves them forever; the payloads are what need a retention policy, and without one the
    off-chain store simply inherits the growth problem the ledger shed."""


@dataclass(frozen=True)
class AttackConfig:
    """What the malicious fraction of the population does."""

    knowledge: AttackerKnowledge = AttackerKnowledge.K1_MECHANISM

    lies_about_resources: bool = True
    """Advertises an empty queue, max CPU and the best link. The primary attack."""

    queue_lie_fraction: float = 0.0
    """Fraction of its true queue delay the node admits to. 0.0 is the canonical attack from
    the motivating scenario: "queue empty", whatever the truth.

    Separate from the capability lie because the two are different attacks with different
    detectability. Queue depth is unverifiable instantaneous state, so claiming zero costs
    nothing and cannot be checked. Claimed CPU and bandwidth are bounded by physics and by
    what the node has previously delivered, so they can only be stretched so far."""

    capability_lie_aggression: float = 0.9
    """How far claimed CPU, bandwidth and link latency are pushed toward the best *plausible*
    values. A liar that claims 13 GHz is caught by a bounds check and is not an interesting
    adversary; one that claims the best numbers a real node could have is."""

    camouflage: bool = False
    """Report true hardware - CPU, link, memory, battery - and lie only about the queue (D-40).
    The default liar pushes every capability 90% of the way to the best plausible value, so its
    adverts cluster (claimed CPU sd 0.08 GHz against 0.87 for honest nodes, D-37) and a network
    can learn the lie's shape without trust. A camouflaged liar's claims are drawn from the same
    distribution as honest nodes'; claiming a short queue is what honest idle nodes do too."""

    plausible_cpu_ghz_max: float = 4.5
    plausible_latency_s_min: float = 0.002
    plausible_bandwidth_mbps_max: float = 100.0

    drop_prob: float = 0.5
    delay_factor: float = 0.0
    """Multiplier on service time when the node chooses to stall. 0 disables."""

    corrupt_prob: float = 0.0
    """Probability of returning a plausible wrong result. Only caught by spot-check."""

    targets: tuple[Criticality, ...] = (Criticality.SAFETY_CRITICAL,)
    """Selective targeting: misbehave only on these classes, behave on everything else."""

    contests_nondelivery: bool = True
    """File a signed completion claim for a task that was never returned, turning a drop into
    a dispute that scores no trust at all. It costs the attacker nothing, so any adversary that
    knows the mechanism (K1 and above) does it; K0 does not, because it does not know to."""

    zone_hopping_fraction: float = 0.0
    """Fraction of attackers that, on being burned in their current zone, move to one where
    they have no local history (D-22). Whitewashing without a new identity: the operator
    anchor (D-05) stops a fresh pseudonym, but nothing stops a node driving somewhere else.
    This is the threat a shared ledger is actually supposed to defend against, and random
    mobility does not test it."""

    hop_cooldown_s: float = 20.0
    """Minimum interval between relocations. Without it a burned node thrashes: under a shared
    ledger there is no zone that will have it, so it would re-hop on every check, tens of
    thousands of times per run. Relocating means physically driving into another RSU's
    coverage, and that takes a dwell-scale amount of time."""

    on_off: bool = False
    duty_cycle_s: float = 20.0

    whitewash: bool = False
    """Once its record is worse than a fresh one - any violation, or safety-critical trust
    below the prior on some evidence - the attacker leaves and re-registers under a new id with
    the same operator's sponsorship (D-42). The attack D-05's operator anchor was designed for."""

    attacker_operators: int = 0
    """If set, attackers are sponsored only by the first this-many operators - a careless or
    compromised operator. 0 spreads them across all operators like honest nodes."""

    collusion: bool = False
    """Malicious fog nodes form one colluding ring (D-33). A ring member picked to spot-check
    another member's result reports it correct whatever it contains - the one place in the
    design where a node's peers, rather than a vehicle and an RSU, decide its score."""
    """Period of the on-off cycle when on_off is set."""

    k2_floor_margin: float = 0.05
    """K2 only: stop defecting once weighted trust is within this of the floor (D-08)."""

    cheat_operators: int = 0
    """Operator-selective attacker (Step 2): if set, cheat only the cars of this many operators,
    starting with the one after the attacker's own sponsor, and serve every other car honestly.
    With six operators, 5 spares only its sponsor's cars; 1 cheats one operator's. 0 cheats all."""

    retarget_at_s: float = 0.0
    """With cheat_operators: at this time move on to the next operators' cars, which it has not
    cheated before - the case where only evidence from other operators can warn them."""

    colluding_operator: bool = False
    """Colluding witness (Step 2): the attackers' sponsoring operator's cars sign an on-time
    delivery whenever one of its attackers fails their job, and its RSUs co-sign it. An honest
    RSU that relayed the job saw no result and files the truth; a remote peer cannot tell.
    Use with attacker_operators=1, so every attacker has the one colluding sponsor."""

    sybil_cars: int = 0
    """Own cars as requesters (Step 2): each attacker controls this many fake cars that send it
    small urgent jobs, which it serves perfectly. The deliveries are real, so every witness signs;
    only the per-pair evidence cap (D-33) limits what they buy."""

    sybil_rate: float = 0.5

    rejoin_honest_s: float = 0.0
    """With whitewash: after each rejoin the attacker is honest in both channels for this long,
    rebuilding trust under the new identity before it cheats again (Step 2, the stronger rejoin
    attacker). 0 cheats from the first job."""

    frame_rivals: bool = False
    """Colluding operator framing its rivals (Step 2, C5): the attackers' sponsor's cars claim
    non-delivery for every job a rival operator's helper delivers to them - fake failures at
    scale, signed by whichever RSU attests, or unsigned. Use with attacker_operators=1."""

    tamper: str = "off"
    """B1 (docs/review-dec-checks.md): the sponsor op00 removes failure receipts about its own
    helpers. "central": one database every operator can write, so it deletes them all.
    "ledger": a deletion of a receipt another operator filed is refused and detected; receipts
    its own RSU would file (its own zone, unsigned) it simply never files. "off": no tampering."""

    frame_rivals_rsu: bool = False
    """With frame_rivals (review check (a), docs/review-dec-checks.md): when the RSU filing a
    framed receipt is the sponsor's own, it also drops the helper's completion claim, so the
    car's "never arrived" stands undisputed. Off reproduces frame_rivals unchanged."""

    frame_share: float = 1.0
    """With frame_rivals (adaptive framing, 7 Dec): the sponsor frames only this share of rival
    helpers, chosen by a hash of the helper's id (no random draw), so that each framing car disputes
    with at most about half of the parties it deals with and is not set aside as withholding.
    1.0 frames every rival helper and reproduces frame_rivals unchanged."""
    """Fake jobs per second per attacker, spread round-robin over its fake cars."""

    mix: tuple = ()
    """Mixed attacker types (Step 2): a tuple of AttackConfig. When set, each attacker draws one
    entry at spawn and behaves as that type for life, including after a rejoin or a move. The
    run-level switches (whitewash, collusion, zone hopping, sponsoring operators) still come
    from this config. Empty means every attacker is this config, as before."""


@dataclass(frozen=True)
class ProbeConfig:
    """RSU-issued challenge tasks: the earned on-ramp out of the cold start (D-27).

    The cold-start problem measured in D-23 is not that the floor is too high in the abstract.
    It is that the only dimension carrying real weight for safety-critical work - correctness -
    is the one dimension that cannot be observed for free, so it sits near the prior and drags
    the weighted score down no matter how well a node actually behaves. Measured: honest nodes
    accumulate ~18 pieces of evidence on timeliness, honesty and availability but only ~1.5 on
    correctness, and land at 0.585 weighted against a 0.60 floor.

    A probe is a task the RSU already knows the answer to. It is issued by the RSU, not by a
    vehicle, and it is shaped exactly like a real safety-critical task: same deadline, same
    compute, same payload sizes. Three consequences, and all three are the point:

      * correctness is verified for free - no duplicate execution, because the reference answer
        is what made it a probe in the first place;
      * a node that drops safety-critical work cannot tell a probe from the real thing, so it
        drops probes too, which is what makes a class-selective attacker observable at all;
      * a newcomer earns its way in on the RSU's budget rather than on a vehicle's real work.

    Probes cost node capacity, and that cost is charged: they queue on the node exactly like
    real tasks, and ``probe_load_fraction`` reports what fraction of served work they were.
    """

    enabled: bool = False
    """Off by default. Against a baseline that already has evidence-weighted trust, probes are
    a null on every metric on both seed sets - deadline miss -0.5pp [-2.7, +1.7] and -0.6pp
    [-2.5, +1.3] - for about 3% of offload capacity. The -3.9pp improvement first attributed to
    them was measured before evidence weighting became the default, and the two do not stack.

    Kept because they are the only source of class-specific evidence a stranger can obtain, so
    class segmentation (D-28) does not function without them."""

    rate_per_zone: float = 1.5
    """Probes issued per second per zone. Sets how fast a newcomer can earn admission."""

    max_per_node: int = 8
    """Stop probing a node once it has this many. Probation is meant to end; a node that has
    answered eight indistinguishable safety-critical challenges has been asked enough."""

    target_uncertainty: float = 0.25
    """Only probe nodes above this uncertainty - the same threshold that defines probation
    (D-07), so the on-ramp and the graduation test agree on who is still a stranger."""


@dataclass(frozen=True)
class DagConfig:
    """Pipelined applications (the brief's optional DAG tasks, D-44).

    A share of efficiency jobs become a four-step diamond - detect, then track and map in
    parallel, then fuse - with the job's one deadline shared by all four. Each step is
    scheduled like any task, on any node, once its parents' results are back at the vehicle.
    A step that is dropped or wrong fails the whole job."""

    enabled: bool = False
    share: float = 0.3
    stage_work: float = 0.5
    """Each step's compute and input as a fraction of an efficiency task's."""


@dataclass(frozen=True)
class OperatorConfig:
    """Operator deposits and operator-level trust (D-05, built in D-42).

    Every operator lodges a deposit. Each permanent violation by one of its nodes is slashed
    from it, and a new node starts at the trust prior scaled by what is left: an operator whose
    nodes keep getting caught sponsors newcomers who start lower, and once the deposit is gone
    it can register no one. Honest nodes of that operator pay the same price - which is the
    cost this mechanism has to be measured against."""

    enabled: bool = False
    deposit: float = 10.0
    slash_per_violation: float = 1.0


@dataclass(frozen=True)
class SimConfig:
    horizon_s: float = 60.0
    step_dt: float = 0.01
    seed: int = 0

    churn: ChurnConfig = field(default_factory=ChurnConfig)
    tasks: TaskConfig = field(default_factory=TaskConfig)
    trust: TrustConfig = field(default_factory=TrustConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    disputes: DisputeConfig = field(default_factory=DisputeConfig)
    vehicles: VehicleConfig = field(default_factory=VehicleConfig)
    zones: ZoneConfig = field(default_factory=ZoneConfig)
    probes: ProbeConfig = field(default_factory=ProbeConfig)
    migration: MigrationConfig = field(default_factory=MigrationConfig)
    operators: OperatorConfig = field(default_factory=OperatorConfig)
    dag: DagConfig = field(default_factory=DagConfig)

    node_resources: bool = True
    """Fog nodes have finite memory and a battery (D-32). A task that does not fit in free
    memory runs three times slower; a node below 15% battery throttles to half speed. Both
    are advertised, and both can be lied about."""

    extended_reward: bool = True
    """Add the brief's Energy, LoadImbalance and MigrationCost terms to the realised reward
    (D-32). Off reproduces the pre-D-30 reward exactly."""

    eligibility_mode: str = "threshold"
    """``threshold``: a node is eligible if its weighted trust clears the floor, and a node
    with no record is excluded outright. ``lcb``: eligibility uses a lower confidence bound,
    ``weighted - lcb_kappa * uncertainty``, so a node is penalised continuously for how little
    is known about it rather than switched on and off.

    The motivation is the shape of the threshold curve (D-23): a stranger's weighted trust is a
    point mass exactly at the prior, so the floor is a binary switch - at or below the prior it
    admits everyone, just above it admits nobody, and there is no interpolation. An LCB spreads
    candidates out by how much evidence they carry, which is what a continuous trade-off needs."""

    lcb_kappa: float = 0.5
    """How hard uncertainty is penalised under ``lcb`` eligibility. At 0.5 a stranger
    (uncertainty 1.0, trust at the 0.50 prior) scores 0.0, and a well-evidenced node scores
    close to its weighted trust."""

    urgent_fallback_min: int = 0
    """Small-pool fallback for urgent jobs (gate tuning, supervisor 26 Nov 2026). When fewer than
    this many helpers pass the urgent trust floor, the gate also admits helpers whose weighted
    trust is within ``urgent_fallback_margin`` below it - never one with a violation, a dispute
    flag or no record. 0 is off, which is every result before the tuning."""

    urgent_fallback_margin: float = 0.10

    feature_floors: tuple = ()
    """(criticality value, floor) pairs the scheduler network is shown instead of the gate's
    floors. Gate tuning (26 Nov 2026) moves the floors at test time only, so the networks keep
    seeing the floors they were trained with while the gate, the attackers and the measures use
    the tuned ones. Empty: the network sees the gate's floors, as in every earlier result."""

    reward_shaping: str = "none"
    """``potential`` adds the potential-based term gamma * Phi(s') - Phi(s) to each decision's
    reward, with Phi(s) the mean trust of the candidates in front of the agent (D-43). It is
    how the design lets trust into the reward without making the policy agree with the ledger.
    With one-step credit per task, s' is terminal (Phi = 0), so the term is -Phi(s): the same
    for every action at a decision. It shifts the value target and cannot move the policy."""

    shaping_weight: float = 1.0

    trust_floor_enabled: bool = True
    """Applied uniformly to every trust-bearing variant (D-06). The no-trust control sets
    ledger.enabled = False, which disables this too."""

    rule_margin: float = 0.1
    """The trust-threshold rule's margin above the class floor (TrustThreshold). Its default was
    set by design; Step 2 tunes it on the training window (experiments/tune_rule.py)."""

    spot_check_rate: float = 0.05
    """p. Fraction of tasks duplicated to a high-trust node to verify correctness."""

    spot_check_probation_bias: float = 3.0
    """Multiplier on p for probationary nodes: evidence arrives fastest where it is scarcest."""

    probation_kappa: float = 0.3
    """UCB-style uncertainty bonus on best-effort traffic (D-07)."""

    learned_probation: bool = False
    """F1 (27 Nov 2026): the learned scheduler also routes the reserved share of best-effort jobs to the
    least-known helper (D-07), as the rule schedulers always have. Off reproduces Stage 2."""

    probation_budget: float = 0.2
    """Fraction of best-effort tasks routed to the least-known candidate regardless of what it
    advertises (D-07). Without this the cold-start loop never closes: an uncertainty bonus can
    make an unknown node *eligible*, but if the ranking still picks the best-looking claim,
    the unknown node is never selected, never generates evidence, and never graduates. That
    failure is not hypothetical — it is what the first run of this simulator did."""

    probation_pool_reference: int = 22
    """Candidate-pool size the base budget was tuned against (one zone, ~22 nodes).

    A fixed fraction of best-effort traffic does not scale: spread over 143 candidates across
    three zones it left 66% of live nodes registered but never scored, which bounded every
    trust-based result in phases 1-2. The reservation now scales with the pool, so coverage
    per candidate stays roughly constant as the network grows."""

    probation_budget_cap: float = 0.6
    """Ceiling on the scaled reservation. Best-effort traffic is the cheap class, but it is not
    free, and an uncapped rule would hand all of it to unknown nodes in a large network."""

    obu_cpu_ghz: float = 0.7
    """Fallback: a task with no eligible candidate runs on the vehicle's own unit. The trust
    floor must not be able to make tasks disappear, or a strict policy would look free.

    Deliberately too slow for a safety-critical deadline (30 Mcycles / 0.7 GHz = 43 ms against
    a 40 ms budget). That is the premise of the whole problem: the on-board unit cannot finish
    everything in time, so refusing to offload is a real cost and shows up as deadline misses."""

    rsu_id: str = "rsu-agent-0"
    """Single zone for now. Phase 2 introduces one agent per zone."""

    rsu_operator: str = "op00"
    """The local RSU's sponsoring operator. Attestation must cross an operator boundary, so a
    task served by a node from op00 is attested by a different consortium peer (D-12)."""

    def with_churn(self, churn_rate: float) -> "SimConfig":
        return replace(self, churn=replace(self.churn, churn_rate=churn_rate))

    def with_attacker_fraction(self, fraction: float) -> "SimConfig":
        return replace(self, churn=replace(self.churn, attacker_fraction=fraction))

    def with_seed(self, seed: int) -> "SimConfig":
        return replace(self, seed=seed)

    def with_zones(self, n_zones: int = 3, move_probability: float = 0.5,
                   trust_mode: str = "shared") -> "SimConfig":
        return replace(self, zones=replace(
            self.zones, n_zones=n_zones, move_probability=move_probability,
            trust_mode=trust_mode))

    def with_sc_floor(self, floor: float) -> "SimConfig":
        """Move the safety-critical trust floor.

        Its relationship to ``trust.prior`` is the thing to watch: a floor above the prior
        makes every stranger ineligible for the class, and under churn most candidates are
        strangers. The effect is large but it moved once probation coverage was fixed: at
        the default prior 0.50 and floor 0.60 it was 99.6% of safety-critical tasks with no
        eligible candidate at all (D-23), and is 6.7% since the pool-scaled reservation landed.
        What remains is subtler and is what probes address - honest nodes reach 0.585 weighted
        against the 0.60 floor, so only 31% of them ever clear it (D-27).
        """
        classes = dict(self.tasks.classes)
        sc = classes[Criticality.SAFETY_CRITICAL]
        classes[Criticality.SAFETY_CRITICAL] = replace(sc, trust_floor=floor)
        return replace(self, tasks=replace(self.tasks, classes=classes))

    def feature_floor(self, criticality: Criticality) -> float:
        """The trust floor the scheduler network is shown for this class (see feature_floors)."""
        for value, floor in self.feature_floors:
            if value == criticality.value:
                return floor
        return self.tasks.classes[criticality].trust_floor

    def with_probes(self, enabled: bool = True, **kw) -> "SimConfig":
        """Turn the RSU probe on-ramp on or off. The off arm is the control for D-27."""
        return replace(self, probes=replace(self.probes, enabled=enabled, **kw))

    def with_evidence_weighted_trust(self, enabled: bool = True) -> "SimConfig":
        return replace(self, trust=replace(self.trust, evidence_weighted=enabled))

    def with_class_segmented_trust(self, enabled: bool = True) -> "SimConfig":
        """Score each class from its own evidence (D-28). Pairs with with_probes."""
        return replace(self, trust=replace(self.trust, class_segmented=enabled))

    def with_eligibility(self, mode: str, kappa: float = 0.5) -> "SimConfig":
        return replace(self, eligibility_mode=mode, lcb_kappa=kappa)

    def legacy(self) -> "SimConfig":
        """The pre-D-30 world: parked vehicles, fixed links, no migration, the original reward.

        Every finding recorded in D-01 to D-29 was measured on this world. Kept so those
        numbers stay reproducible after the brief-completion work changed the defaults.
        """
        return replace(
            self,
            vehicles=replace(self.vehicles, mobile=False),
            migration=replace(self.migration, enabled=False, transfer_enabled=False),
            node_resources=False,
            extended_reward=False,
            disputes=replace(self.disputes, timestamp_tolerance_s=float("inf")),
            trust=replace(self.trust, implied_correctness="off"),
        ).pre_d40()

    def pre_d40(self) -> "SimConfig":
        """The defaults before D-40: Fabric's 2 s block (evidence visible after 5.01 s) and no
        urgent dispute detector. D-30 to D-39 were measured with these."""
        cfg = self.with_ledger_timing(2.0, 1.0)
        return replace(cfg, disputes=replace(cfg.disputes, urgent_detector=False, verifiers=1))

    def with_ledger_timing(self, block_s: float, cache_s: float) -> "SimConfig":
        """Set the Fabric block timeout (the epoch follows it) and the mirror refresh (D-38).

        Visibility lag = 0.012 + 2 * block_s + cache_s. The default (2.0, 1.0) is Fabric's default
        BatchTimeout and gives 5.01 s; (0.5, 0.25) gives 1.26 s. Faster halves urgent deadline
        misses for the learned scheduler, and lets careful attackers qualify sooner too - see D-38
        before changing it.
        """
        return replace(self, ledger=replace(self.ledger, block_interval_s=block_s,
                                            epoch_s=block_s, cache_refresh_s=cache_s))

    def hardened(self) -> "SimConfig":
        """The D-40 defence pair: 0.5 s Fabric blocks (evidence visible in 1.26 s instead of
        5.01 s) and the urgent-only dispute detector. The faster ledger alone lets careful
        attackers qualify sooner (D-38); the detector is what catches them once they have."""
        cfg = self.with_ledger_timing(0.5, 0.25)
        return replace(cfg, disputes=replace(cfg.disputes, urgent_detector=True, verifiers=2))

    def with_trace(self, path: str, window: tuple[float, float]) -> "SimConfig":
        """Replay real traffic from a SUMO trace instead of the ring road (D-39)."""
        return replace(self, vehicles=replace(self.vehicles, mobile=True, trace_file=str(path),
                                              trace_window_s=window))

    def with_trust_mode(self, mode: str) -> "SimConfig":
        return replace(self, zones=replace(self.zones, trust_mode=mode))

    def no_trust(self) -> "SimConfig":
        """The deliberate control: no ledger, no trust, no floor."""
        return replace(
            self,
            ledger=replace(self.ledger, enabled=False),
            trust_floor_enabled=False,
        )
