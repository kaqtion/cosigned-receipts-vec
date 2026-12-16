"""Step 2, staged (supervisor, email 5): every setting tied to the claim it supports.

Common protocol: LuST corridor 1 unless stated; trained on 07:30-08:00 with 120 s episodes, 120
iterations, against the training mix (obvious, subtle, camouflaged, on-off); tested on held-out
08:00-08:30, 300 s runs, steady state after 60 s.

Seeds (supervisor, email 8): the pilots chose the network count and which claims are made, so
Stage 2 and 3 use none of their seeds. Training seeds 124000-133000 (the pilots used
121000-123000); test seeds 87011/87013/87037/87041/87049 (the pilots and Step 1 used
86011/86017/86027/86029/86041, kept as PILOT_EVAL_SEEDS). Pilot results are reported as pilots only.

The design (D-50): strict co-signing - only an independent RSU on the spot co-signs - with unsigned
receipts scoring bad news only. Every receipt-based method runs on it and every network is trained
on it. The rule as built appears only in the colluding setting, to show the attack; Beta has no
co-signing by construction.

Methods
  proposed     GAT+MAPPO with four-dimensional trust and the urgent gate (row 8)
  notrust      the same network with no trust anywhere (row 6b)
  local        the proposed networks with per-RSU trust instead of the shared ledger
  nognn        MAPPO without the graph network (row 5)
  scalar       one trust score instead of four (row 7)
  selfreport   proposed, trained and tested with receipts plus self-reports
  rule         the best rule: trust threshold, then fastest claim (row 3b)
  beta         the same rule over Beta reputation from cars' ratings (reputation baseline)
  betanet      our network and gate, with Beta reputation as its trust (supervisor, email 8): the
               same trust slots, filled by Beta's one on-time score, and none of our receipt checks.
               Separates the trust model from the scheduler. Run first (--beta-first).
  mct          minimum completion time, no trust (classical baseline)

Stage 1 is the smoke test (--smoke). Stage 2 and stage 3 are SETTINGS below.

Run:  python -u -m experiments.step2_main --count
      python -u -m experiments.step2_main --smoke
      python -u -m experiments.step2_main --stage 2 [--device cuda]   # trains what it needs, resumes
      python -u -m experiments.step2_main --stage 2 --beta-first      # ours + betanet first, then the rest
      python -u -m experiments.step2_main --stage 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

from experiments.phase15_lust_all import (CORRUPTED, EVAL_HORIZON, LEARNED, MISSED, WARMUP,
                                         learned_policy, windows)
from experiments.phase15_lust_all import EVAL_SEEDS as PILOT_EVAL_SEEDS
from experiments.step2 import (SEVEN, Step2Simulation, beta, colluding, corridor2, previous_session,
                               with_attack, with_returning, world)
from verisched.traces import LUST_TEST, LUST_TRAIN
from verisched.enums import Criticality

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "checkpoints" / "step2"
POOLS = ROOT / "results" / "step2_pools"
WORKERS = 10
EPISODE_S = 120.0
ITERATIONS = 120
TRAIN_SEEDS = tuple(124000 + 1000 * i for i in range(10))
EVAL_SEEDS = (87011, 87013, 87037, 87041, 87049)
DEVICE = "cpu"
"""Where training's PPO update runs (--device). Every network of the run uses the same one."""

# name -> (row in LEARNED, trained/tested with self-reports)
LEARNED_ROWS = {"proposed": (LEARNED[5], False), "notrust": (LEARNED[3], False),
                "local": (LEARNED[5], False), "nognn": (LEARNED[1], False),
                "scalar": (LEARNED[4], False), "selfreport": (LEARNED[5], True),
                "operator": (LEARNED[5], False), "betanet": (LEARNED[5], False),
                # Fixed design (27 Nov, docs/assessment-27nov.md): retrained with the fixes the
                # validation probe adopted (experiments/v2_config.json).
                "proposed_v2": (LEARNED[5], False), "betanet_v2": (LEARNED[5], False)}
# Per-operator trust ("operator") likewise has its own networks, trained with per-operator trust
# (supervisor, email 7: the selective setting's per-operator arm had reused shared-trained ones).
# Per-RSU trust ("local") has its own networks, trained with per-RSU trust (supervisor, email 6:
# reusing ours would test them on a trust signal they never saw). Nothing reuses another's now.
NETS_OF: Dict[str, str] = {"betanet_wj": "betanet", "betanet_cred": "betanet", "betanet_rsu": "betanet"}
FILTERED = {"betanet_wj": "wj", "betanet_cred": "cred"}
# Review check (h), docs/review-dec-checks.md: Beta with strict co-signing applied to ratings, in our
# scheduler (Beta's networks) and in the plain-Beta threshold rule.
RSU_CHECKED = {"betanet_rsu": "rsu", "beta_rsu": "rsu"}
"""Filtered-Beta baselines for A3 (docs/a3-filtered-beta.md): Beta inside our scheduler on its own saved
networks, with an unfair-rating filter added at test time (TrustConfig.rating_filter)."""
TUNING = ROOT / "results" / "rule_tuning.json"
"""The rule's and Beta's margins, tuned on the training window (experiments/tune_rule.py)."""
HEURISTICS = {"rule": "trust_threshold", "beta": "trust_threshold", "mct": "mct", "beta_rsu": "trust_threshold"}


def heuristic(method: str) -> str:
    """The policy a hand-written method runs. Beta ranks by claim or by reputation, whichever
    experiments/check_beta.py chose on the training window (supervisor, email 7)."""
    if method in ("beta", "beta_rsu") and TUNING.exists():
        return json.loads(TUNING.read_text()).get("beta_policy", HEURISTICS[method])
    return HEURISTICS[method]

# Networks per method. Estimated from the learning-curve pilot (3 networks each, held-out test,
# 120 iterations): the safety gap to no-trust (3.9 points) needs 2 per method for 80% power; the
# deadline cost (0.32 points) needs 10; a 0.5-point ablation gap needs 8. Stage 3 uses the first 5.
NETWORKS = {"proposed": 10, "notrust": 10, "local": 10, "nognn": 8, "scalar": 8, "selfreport": 5,
            "operator": 10, "betanet": 10}
STAGE3_NETWORKS = 5

SELECTIVE = ("selective", "selective-one", "selective-move")
STAYTIME = ("camouflaged", "careful")
MAIN = ("proposed", "notrust", "local", "rule", "beta", "betanet")
BETA_FIRST = ("proposed", "betanet")
"""Trained, then tested in default (7 attackers), before anything else (email 8)."""

# name -> stage, claim, attacks, {method: arms}. An arm is a variant of the setting's world.
SETTINGS: Dict[str, dict] = {
    # The rule also runs under the co-signing rule as built: our gap must not come from the
    # receipt policy (supervisor, email 6). Beta has no co-signing, so the policy cannot touch it.
    "default": dict(stage=2, claim="C1 safety, C2 deadline cost, C3 sharing, C6 components",
                    attacks=SEVEN, methods={m: ("-",) for m in MAIN + ("nognn", "scalar", "mct")}
                    | {"rule": ("-", "asbuilt")}),
    "att10": dict(stage=2, claim="C1 at a lower attacker share",
                  attacks=SEVEN, methods={m: ("-",) for m in MAIN}),
    "att40": dict(stage=2, claim="C1 at a higher attacker share",
                  attacks=SEVEN, methods={m: ("-",) for m in MAIN}),
    "mixed": dict(stage=3, claim="C1 with all seven types in one run",
                  attacks=("all",), methods={m: ("-",) for m in MAIN}),
    "corridor2": dict(stage=3, claim="C1 on a second, longer corridor (5 zones), no retraining",
                      attacks=SEVEN, methods={m: ("-",) for m in MAIN}),
    "shortstay": dict(stage=2, claim="C3 sharing matters more when helpers stay 10 s",
                      attacks=STAYTIME, methods={m: ("-",) for m in ("proposed", "notrust", "local")}),
    "selective": dict(stage=2, claim="C4 cross-operator evidence: shared vs per-operator trust",
                      attacks=SELECTIVE, methods={"proposed": ("shared",), "operator": ("operator",),
                                                  "rule": ("shared", "operator"),
                                                  "notrust": ("shared",)}),
    "colluding": dict(stage=3, claim="C5 co-signing by an independent RSU stops a colluding operator",
                      attacks=("careful",), methods={"proposed": ("asbuilt", "strict"),
                                                     "rule": ("asbuilt", "strict"),
                                                     "notrust": ("strict",), "beta": ("-",)}),
    "sybil": dict(stage=3, claim="C5 fake own cars, per-car cap off / 3 per minute",
                  attacks=("sybil",), methods={m: ("0", "3") for m in ("proposed", "rule", "beta")}
                  | {"notrust": ("0",)}),
    "badmouth": dict(stage=3, claim="C5 the unsigned-receipt fallback under 10% bad-mouthing cars",
                     attacks=("all",), methods={"proposed": ("-",), "rule": ("-",)}),
    "framing": dict(stage=3, claim="C5 a colluding operator filing fake failures against its rivals",
                    attacks=("all",), methods={m: ("none", "frame") for m in ("proposed", "rule", "beta")}),
    "prior": dict(stage=3, claim="sensitivity: starting trust 0.3 / 0.4 / 0.6 (0.5 is 'mixed')",
                  attacks=("all",), methods={m: ("0.3", "0.4", "0.6") for m in ("proposed", "rule")}),
    "selfreport": dict(stage=3, claim="C7 receipts only, not receipts plus self-reports",
                       attacks=SEVEN, methods={"selfreport": ("-",)}),
    "return50": dict(stage=3, claim="C8 cold start: half the helpers return with their record",
                     attacks=SEVEN, methods={m: ("-",) for m in ("proposed", "notrust", "rule")}),
    "whitewash": dict(stage=3, claim="limitation: rejoin, then 30 s honest, then cheat; deposits, "
                      "one bad operator", attacks=("rejoin",),
                      methods={m: ("-", "deposits") for m in ("proposed", "notrust", "rule")}),
    "cars72": dict(stage=3, claim="sensitivity: 72 connected cars",
                   attacks=SEVEN, methods={m: ("-",) for m in ("proposed", "notrust", "rule")}),
    "noedge": dict(stage=3, claim="sensitivity: no edge servers",
                   attacks=SEVEN, methods={m: ("-",) for m in ("proposed", "notrust", "rule")}),
}


# ------------------------------------------------------------------------------- configs

def design(cfg):
    """Strict co-signing with the bad-news-only fallback (D-50)."""
    return replace(cfg, disputes=replace(cfg.disputes, attestation="local", unsigned="failures"))


def base_world(attack: str, method: str, window):
    nets = NETS_OF.get(method, method)
    gate = nets != "notrust"
    migration = LEARNED_ROWS[nets][0][5] if nets in LEARNED_ROWS else True
    cfg = design(world(attack, window, gate, migration))
    if LEARNED_ROWS.get(nets, (None, False))[1]:
        cfg = replace(cfg, trust=replace(cfg.trust, self_reports=True))
    if method == "local":
        cfg = cfg.with_trust_mode("local")
    elif method == "operator":
        cfg = cfg.with_trust_mode("operator")
    if method in ("rule", "beta", "beta_rsu") and TUNING.exists():
        cfg = replace(cfg, rule_margin=json.loads(TUNING.read_text())["beta" if method == "beta_rsu" else method])
    if method in ("betanet", "betanet_v2", "betanet_rsu") or method in FILTERED:
        cfg = beta(cfg)          # trained and tested on Beta trust
    if method.endswith("_v2"):
        cfg = v2(cfg, method)
    return cfg


V2_FILE = ROOT / "experiments" / "v2_config.json"
"""Which fixes the probe adopted (docs/probe-f1f2.md): {"F1": bool, "F2": bool}."""


def v2(cfg, method: str):
    conf = json.loads(V2_FILE.read_text())
    if conf["F1"]:
        cfg = replace(cfg, learned_probation=True)
    if conf["F2"] and method == "proposed_v2":
        cfg = replace(cfg, trust=replace(cfg.trust, model="receipt_beta"))
    return cfg


def setting_cfg(setting: str, arm: str, attack: str, method: str, window=LUST_TEST):
    # Arm suffixes (docs/review-dec-checks.md): "_r2" switches rule R2 on; "_ops<n>" sets the number of
    # operators; "_skew<ms>" gives every device a fixed clock offset of up to that many ms. Each is that
    # arm with the one change, and suffixes may be combined in any order.
    # Runs of 7 Dec: "_rc" switches the relay check on; "_fs<pct>" frames only that share of rival helpers.
    r2, rc, n_ops, skew_ms, frame_share = False, False, None, 0.0, 1.0
    while True:
        m = re.search(r"_(r2|rc|ops\d+|skew\d+|fs\d+)$", arm)
        if not m:
            break
        tok, arm = m.group(1), arm[:m.start()]
        if tok == "r2":
            r2 = True
        elif tok == "rc":
            rc = True
        elif tok.startswith("ops"):
            n_ops = int(tok[3:])
        elif tok.startswith("fs"):
            frame_share = int(tok[2:]) / 100.0
        else:
            skew_ms = float(tok[4:])
    cfg = base_world(attack, method, window)
    if n_ops is not None:
        cfg = replace(cfg, churn=replace(cfg.churn, n_operators=n_ops))
    if skew_ms:
        cfg = replace(cfg, disputes=replace(cfg.disputes, clock_skew_s=skew_ms / 1000.0))
    if setting == "att10" or setting == "att40":
        cfg = replace(cfg, churn=replace(cfg.churn, attacker_fraction=0.10 if setting == "att10" else 0.40))
    elif setting == "corridor2":
        cfg = corridor2(cfg)
    elif setting == "shortstay":
        cfg = replace(cfg, churn=replace(cfg.churn, churn_rate=0.1))
    elif setting == "selective":
        cfg = cfg.with_trust_mode(arm)
    elif setting == "tamper":
        # B1 (docs/review-dec-checks.md): the collusion control world, with the sponsor tampering.
        cfg = with_attack(cfg, "careful")
        cfg = replace(cfg, attack=replace(cfg.attack, attacker_operators=1, tamper=arm))
    elif setting == "colluding" and arm == "none":
        # A3 control: the same careful attackers under one sponsor, whose cars fake nothing.
        cfg = with_attack(cfg, "careful")
        cfg = replace(cfg, attack=replace(cfg.attack, attacker_operators=1))
    elif setting == "colluding":
        cfg = colluding(cfg, "remote" if arm == "asbuilt" else "local")
    elif arm == "asbuilt":
        cfg = replace(cfg, disputes=replace(cfg.disputes, attestation="remote"))
    elif setting == "sybil":
        cfg = replace(cfg, disputes=replace(cfg.disputes, pair_evidence_cap=int(arm), pair_window_s=60.0))
    elif setting == "badmouth" and arm != "none":   # "none": the A3 control, no selfish cars
        cfg = replace(cfg, vehicles=replace(cfg.vehicles, selfish_fraction=0.10, withhold_prob=0.6,
                                            false_timestamp_prob=0.5))
    elif setting == "return50":
        cfg = replace(cfg, churn=replace(cfg.churn, returning_share=0.5))
    elif setting == "whitewash":
        cfg = replace(cfg, attack=replace(cfg.attack, whitewash=True))
        if arm == "deposits":
            cfg = replace(cfg, operators=replace(cfg.operators, enabled=True),
                          attack=replace(cfg.attack, attacker_operators=1))
    elif setting == "framing":
        # Review check (a): "frame_rsu" adds the sponsor's lying RSU.
        cfg = replace(cfg, attack=replace(cfg.attack, attacker_operators=1,
                                          frame_rivals=arm.startswith("frame"),
                                          frame_rivals_rsu=arm.startswith("frame_rsu")))
    elif setting == "prior":
        cfg = replace(cfg, trust=replace(cfg.trust, prior=float(arm)))
    elif setting == "cars72":
        cfg = replace(cfg, vehicles=replace(cfg.vehicles, trace_penetration=0.75))
    elif setting == "noedge":
        cfg = replace(cfg, churn=replace(cfg.churn, n_static_nodes=0))
    if method in ("beta", "betanet", "betanet_v2") or method in FILTERED or method in RSU_CHECKED:
        cfg = beta(cfg)
    elif method == "mct":
        cfg = cfg.no_trust()
    if method in FILTERED or method in RSU_CHECKED:
        cfg = replace(cfg, trust=replace(cfg.trust, rating_filter={**FILTERED, **RSU_CHECKED}[method]))
    if r2:
        cfg = replace(cfg, disputes=replace(cfg.disputes, cosigner_not_car_operator=True))
    if rc:
        cfg = replace(cfg, disputes=replace(cfg.disputes, relay_check=True))
    if frame_share < 1.0:
        cfg = replace(cfg, attack=replace(cfg.attack, frame_share=frame_share))
    return cfg


def model_path(method: str, seed: int) -> Path:
    return MODELS / f"{method}_{seed}.pt"


# ------------------------------------------------------------------------------- plan

def seeds_for(setting: str, method: str) -> Tuple:
    if method in HEURISTICS:
        return (None,)
    nets = NETS_OF.get(method, method)
    n = NETWORKS[nets] if SETTINGS[setting]["stage"] == 2 else min(STAGE3_NETWORKS, NETWORKS[nets])
    return TRAIN_SEEDS[:n]


def cells(stage: int) -> List[Tuple[str, str, str, str]]:
    """Every (setting, arm, attack, method) of a stage."""
    out = []
    for name, s in SETTINGS.items():
        if s["stage"] != stage:
            continue
        for method, arms in s["methods"].items():
            out += [(name, arm, attack, method) for arm in arms for attack in s["attacks"]]
    return out


def eval_jobs(stage: int) -> List[tuple]:
    return [(st, arm, att, m, ts) for st, arm, att, m in cells(stage) for ts in seeds_for(st, m)]


def train_jobs(stages=(2, 3)) -> List[tuple]:
    need: Dict[str, set] = {}
    for stage in stages:
        for st, _, _, m, ts in eval_jobs(stage):
            if ts is not None:
                need.setdefault(NETS_OF.get(m, m), set()).add(ts)
    return [(m, s) for m in LEARNED_ROWS for s in sorted(need.get(m, ()))]


def key(job) -> str:
    return "|".join(str(x) for x in job)


# ------------------------------------------------------------------------------- jobs

def train_job(job) -> str:
    import torch
    from verisched.learning.model import SchedulerNet
    from verisched.learning.train import PPOConfig, train
    torch.set_num_threads(1)
    method, seed, device = job
    (label, encoder, placement, single, gate, migration, _), _ = LEARNED_ROWS[method]
    cfg = replace(base_world("mix", method, LUST_TRAIN), horizon_s=EPISODE_S)
    curve = []
    net = train(cfg, PPOConfig(iterations=ITERATIONS, episode_seed_base=seed, device=device),
                net=SchedulerNet(trust_placement=placement, encoder=encoder), log=lambda *a: None,
                on_iteration=lambda i, n, row: curve.append(row))
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "method": method, "iterations": ITERATIONS,
                "device": device, "curve": curve}, model_path(method, seed))
    return f"{method} {seed}"


def pool_for(cfg, seed: int) -> list:
    """The previous session for return50, cached per (world, test seed): every method inherits
    the same history."""
    digest = hashlib.md5(repr((cfg.attack, cfg.churn, cfg.disputes)).encode()).hexdigest()[:10]
    path = POOLS / f"{seed}_{digest}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    pool = previous_session(replace(cfg.with_seed(seed), horizon_s=EVAL_HORIZON))
    POOLS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_bytes(pickle.dumps(pool))
    tmp.replace(path)
    return pool


def load_net(method: str, seed: int, path: Path = None):
    import torch
    from verisched.learning.model import SchedulerNet
    (_, encoder, placement, *_), _ = LEARNED_ROWS[NETS_OF.get(method, method)]
    net = SchedulerNet(trust_placement=placement, encoder=encoder)
    net.load_state_dict(torch.load(path or model_path(NETS_OF.get(method, method), seed),
                                   weights_only=False)["state_dict"])
    return net


def simulate(setting, arm, attack, method, cfg, net, seed, train_seed) -> Dict:
    if net is not None:
        sim = Step2Simulation(cfg, policy=learned_policy(cfg, net, seed + train_seed))
    else:
        sim = Step2Simulation(cfg, policy_name=heuristic(method))
    if setting == "return50":
        with_returning(sim, pool_for(cfg, seed))
    sim.run()
    return {**windows(sim.task_log), **by_class(sim.task_log), **sim.honest_outcomes(),
            "rejoins": float(sim.metrics.whitewashes),
            "storage_bytes": float(sum(l.stats.storage_bytes for l in sim.ledgers)),
            "ledger_writes": float(sum(l.stats.writes_submitted for l in sim.ledgers)),
            "ratings_filtered": float(sim.witness.get("ratings_filtered", 0))}


def by_class(log) -> Dict[str, float]:
    """Steady-state measures for each deadline class (supervisor, email 8): jobs, missed, sent to
    an attacker, and sent to an attacker and then missed or wrong."""
    out = {}
    for c in Criticality:
        jobs = [r for r in log if r[0] >= WARMUP and r[1] == c.value]
        n = max(1, len(jobs))
        out.update({f"steady_{c.value}_jobs": len(jobs),
                    f"steady_{c.value}_miss": sum(r[2] in MISSED for r in jobs) / n,
                    f"steady_{c.value}_exposure": sum(r[3] for r in jobs) / n,
                    f"steady_{c.value}_harmed": sum(r[3] and (r[2] in MISSED or r[2] == CORRUPTED)
                                                    for r in jobs) / n})
    return out


def eval_job(job) -> List[Dict]:
    import torch
    torch.set_num_threads(1)
    setting, arm, attack, method, train_seed = job
    net = load_net(method, train_seed) if train_seed is not None else None
    rows = []
    for seed in EVAL_SEEDS:
        cfg = replace(setting_cfg(setting, arm, attack, method).with_seed(seed), horizon_s=EVAL_HORIZON)
        rows.append({"_key": key(job), "setting": setting, "arm": arm, "attack": attack,
                     "method": method, "train_seed": train_seed, "seed": seed,
                     **simulate(setting, arm, attack, method, cfg, net, seed, train_seed or 0)})
    return rows


SMOKE_NETS = ROOT / "checkpoints" / "lc_pilot"


def smoke_job(cell) -> str:
    """One short run of a cell on the learning-curve pilot's networks: does it run, and does it
    produce urgent jobs. Not a result."""
    import torch
    torch.set_num_threads(1)
    setting, arm, attack, method = cell
    nets = NETS_OF.get(method, method)
    net = None
    if nets in ("proposed", "notrust", "local", "selfreport"):
        name = "notrust" if nets == "notrust" else "proposed"
        net = load_net(method, 0, SMOKE_NETS / f"{name}_111000_120.pt")
    elif nets in LEARNED_ROWS:
        # No pilot network of this shape; an untrained one still exercises every code path.
        from verisched.learning.model import SchedulerNet
        (_, encoder, placement, *_), _ = LEARNED_ROWS[nets]
        net = SchedulerNet(trust_placement=placement, encoder=encoder)
    cfg = replace(setting_cfg(setting, arm, attack, method).with_seed(EVAL_SEEDS[0]), horizon_s=90.0)
    r = simulate(setting, arm, attack, method, cfg, net, EVAL_SEEDS[0], 0)
    assert r["steady_sc_jobs"] > 0, cell
    return (f"{key(cell):45s} urgent jobs {r['steady_sc_jobs']:5.0f}, to attackers "
            f"{100 * r['steady_sc_exposure']:5.2f}%, missed {100 * r['steady_sc_miss']:5.2f}%, "
            f"harmed {100 * r['steady_sc_harmed']:5.2f}%, unsigned {r['unsigned']:5.0f}")


# ------------------------------------------------------------------------------- driver

# Measured on this machine, 10 workers: a learned 300 s run 183 s, a rule run 65 s; one training
# iteration (120 s episode) about 210 s with 6 to 10 networks training side by side. With the update
# on the GPU an iteration alone took 90 s against 126 s (update 8.5 s against 50 s); side by side
# about 140 s is expected, the episodes' share of 210 s.
LEARNED_RUN_S, RULE_RUN_S, ITERATION_S, ITERATION_GPU_S = 183, 65, 210, 140


def count() -> None:
    nets = train_jobs()
    print(f"  networks to train: {len(nets)} "
          f"({', '.join(f'{m} {sum(1 for x in nets if x[0] == m)}' for m in LEARNED_ROWS)})")
    for stage in (2, 3):
        jobs = eval_jobs(stage)
        learned = sum(len(EVAL_SEEDS) for j in jobs if j[4] is not None)
        heur = sum(len(EVAL_SEEDS) for j in jobs if j[4] is None)
        print(f"\n  stage {stage}: {learned + heur:,} test runs ({learned:,} learned, {heur:,} rule)")
        print(f"    {'setting':11s} {'runs':>6s}  claim")
        for name, s in SETTINGS.items():
            if s["stage"] == stage:
                n = sum(len(EVAL_SEEDS) for j in jobs if j[0] == name)
                print(f"    {name:11s} {n:6d}  {s['claim']}")
        cpu_h = (learned * LEARNED_RUN_S + heur * RULE_RUN_S) / 3600
        print(f"    evaluation about {cpu_h:,.0f} CPU-hours, {cpu_h / WORKERS:.0f} h on {WORKERS} workers")
    print()
    stage2 = train_jobs((2,))
    for label, per in (("CPU only", ITERATION_S), ("update on the GPU", ITERATION_GPU_S)):
        for stage, n in ((2, len(stage2)), (3, len([j for j in nets if j not in stage2]))):
            # Networks train in rounds of WORKERS: five networks take as long as ten.
            h = -(-n // WORKERS) * ITERATIONS * per / 3600
            print(f"  training for stage {stage}, {label}: {n} networks x {ITERATIONS} iterations, "
                  f"about {h:.0f} h on {WORKERS} workers")


def run_pool(fn, jobs, out=None) -> None:
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        futures = {ex.submit(fn, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            res = f.result()
            if out is not None:
                with out.open("a") as o:
                    for r in res:
                        o.write(json.dumps(r) + "\n")
            print(f"  {i}/{len(jobs)} done ({key(futures[f])}), {(time.time() - started) / 60:.0f} min",
                  flush=True)


def run(stage: int, beta_first: bool = False) -> None:
    out = ROOT / "results" / f"step2_stage{stage}.jsonl"
    out.parent.mkdir(exist_ok=True)
    phases = [None]
    if beta_first:
        # Ours and Beta-in-our-network first, in seed pairs, so after the first round both have
        # the same five networks; then they are tested in default (7 attackers) with Beta; 10% / 40% come with the rest.
        phases = [(BETA_FIRST, BETA_FIRST + ("beta",), ("default",)), None]
    for phase in phases:
        nets, methods, settings = phase or (None, None, None)
        todo = [(*j, DEVICE) for j in train_jobs((stage,)) if not model_path(*j).exists()
                and (nets is None or j[0] in nets)]
        todo.sort(key=lambda j: (TRAIN_SEEDS.index(j[1]), list(LEARNED_ROWS).index(j[0])))
        print(f"  training {len(todo)} networks x {ITERATIONS} iterations", flush=True)
        run_pool(train_job, todo)
        done = {json.loads(l)["_key"] for l in out.open()} if out.exists() else set()
        todo = [j for j in eval_jobs(stage) if key(j) not in done
                and (methods is None or (j[3] in methods and j[0] in settings))]
        todo.sort(key=lambda j: j[4] is None)      # learned first: no tail of slow jobs
        print(f"  evaluating {len(todo)} jobs ({len(todo) * len(EVAL_SEEDS)} runs)", flush=True)
        run_pool(eval_job, todo, out)


def smoke() -> None:
    every = [c for stage in (2, 3) for c in cells(stage)]
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        futures = {ex.submit(smoke_job, c): c for c in every}
        failed = 0
        for f in as_completed(futures):
            try:
                print("  ok  " + f.result(), flush=True)
            except Exception as e:                        # report every failure, not the first
                failed += 1
                print(f"  FAIL {key(futures[f])}: {e!r}", flush=True)
    print(f"  {len(every)} cells, {failed} failed, {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", type=int, choices=(2, 3))
    ap.add_argument("--device", default="cpu", help="cuda: the PPO update on the GPU")
    ap.add_argument("--beta-first", action="store_true",
                    help="train and test ours and Beta-in-our-network before the rest")
    a = ap.parse_args()
    DEVICE = a.device
    if a.count:
        count()
    elif a.smoke:
        smoke()
    elif a.stage:
        run(a.stage, a.beta_first)
    else:
        ap.error("give --count, --smoke or --stage")
