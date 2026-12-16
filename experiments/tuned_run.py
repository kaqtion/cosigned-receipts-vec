"""Test reruns on the frozen gate settings (docs/tuning-plan.md section 4; A3 in docs/a3-dishonest-requesters.md).

The frozen settings are experiments/gate_frozen.json, chosen on validation seeds by the committed rule and
committed before any of these runs. Ours' setting is also used by every method that shares our gate (per-RSU,
no-GNN, scalar, per-operator). The networks keep being shown the floors they were trained with
(experiments/tune_gate.apply). Test seeds and networks as in Stage 2; run once.

Phases, run in this order (each resumable; saved jobs are skipped):
  default    ours and Beta inside our scheduler, 7 attackers                         700 runs
  a3         dishonest requesters: badmouth, framing, colluding, with control arms   650 runs
  a3f        the same A3 cells for the two filtered-Beta baselines                   600 runs
  att        10% and 40% attackers, ours and Beta inside our scheduler             1,400 runs
  ablations  the cells that share our gate                                        about 1,500 runs
  rev        checks from ma'am's review of the draft (docs/review-dec-checks.md)    640 runs
             -> results/review_runs.jsonl, so reruns of stored cells keep their own rows

    python -u -m experiments.tuned_run default [a3 att ablations]
    python -u -m experiments.tuned_run --smoke a3      # short runs of every cell, not results
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON
from experiments.step2 import SEVEN
from experiments.step2_main import (EVAL_SEEDS, FILTERED, HEURISTICS, NETS_OF, NETWORKS, SELECTIVE,
                                    STAYTIME, TRAIN_SEEDS, key, load_net, setting_cfg, simulate)
from experiments.tune_gate import apply

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "experiments" / "gate_frozen.json"
OUT = ROOT / "results" / "tuned_runs.jsonl"
OUT_OF = {"rev": ROOT / "results" / "review_runs.jsonl", "b1": ROOT / "results" / "review_runs.jsonl",
          "r2": ROOT / "results" / "review_runs.jsonl", "dec3": ROOT / "results" / "review_runs.jsonl",
          "dec4": ROOT / "results" / "review_runs.jsonl",
          "dec7core": ROOT / "results" / "review_runs.jsonl", "dec7more": ROOT / "results" / "review_runs.jsonl",
          "dec7fresh": ROOT / "results" / "fresh_runs.jsonl",
          "rule20": ROOT / "results" / "rule20_runs.jsonl"}
# Runs of 3 Dec (docs/review-dec-checks.md): 15 fresh test seeds for the threshold rule, so that with the
# five stored seeds it has 20. None of them was used before by any training, tuning, pilot or test step.
NEW_SEEDS = (88001, 88007, 88019, 88037, 88043, 88069, 88079, 88093, 88117, 88129, 88169, 88177, 88211,
             88223, 88237)
# Runs of 7 Dec (docs/review-dec-checks.md): five test seeds never used by any training, tuning, pilot or test
# step, for the confirmatory rerun of the final design (ours + R2 + relay check) against Beta.
FRESH_SEEDS = (89003, 89017, 89021, 89051, 89057)
PHASE_SEEDS = {"rule20": NEW_SEEDS, "dec7fresh": FRESH_SEEDS}
# Runs of 4 Dec: per-device clock offsets (ms; 0 and 10 are stored) and operator counts (2 and 6 are stored).
DEC4_SKEW_MS = (2, 4, 5, 6, 8)
DEC4_OPS = (3, 4)
DEC4_OPS_LAST = 10   # lowest priority: queued last, so it can be dropped if time runs out
WORKERS = 10
GATE_OF = {"proposed": "proposed", "local": "proposed", "nognn": "proposed", "scalar": "proposed",
           "operator": "proposed", "betanet": "betanet", "betanet_wj": "betanet", "betanet_cred": "betanet", "betanet_rsu": "betanet"}
PAIR = ("proposed", "betanet")

PHASES = {
    "default": [("default", "-", a, m) for m in PAIR for a in SEVEN],
    "a3": [("badmouth", arm, "all", m) for arm in ("none", "badmouth") for m in PAIR]
          + [("framing", arm, "all", m) for arm in ("none", "frame") for m in PAIR]
          + [("colluding", "none", "careful", m) for m in PAIR]
          + [("colluding", "asbuilt", "careful", "proposed"), ("colluding", "strict", "careful", "proposed"),
             ("colluding", "strict", "careful", "betanet")],
    # Filtered-Beta baselines for A3 (docs/a3-filtered-beta.md), on Beta's saved networks and frozen gate.
    "a3f": [(s, arm, att, m) for m in FILTERED for s, arms, att in
            (("badmouth", ("none", "badmouth"), "all"), ("framing", ("none", "frame"), "all"),
             ("colluding", ("none", "strict"), "careful")) for arm in arms],
    "att": [(s, "-", a, m) for s in ("att10", "att40") for m in PAIR for a in SEVEN],
    # Review checks (docs/review-dec-checks.md): (a) lying sponsor RSU and rule R2 under framing; (b) honest
    # refused split, on a rerun of the bad-mouthing control; (h) Beta with the RSU check, in our scheduler
    # and in the rule; (i) the best rule under dishonest requesters, with plain Beta as reference.
    "rev": [("framing", arm, "all", "proposed") for arm in ("frame_rsu", "none_r2", "frame_rsu_r2")]
           + [("badmouth", "none", "all", m) for m in PAIR]
           + [(s, arm, att, m) for m in ("betanet_rsu", "beta_rsu", "rule", "beta") for s, arms, att in
              (("badmouth", ("none", "badmouth"), "all"), ("framing", ("none", "frame"), "all"),
               ("colluding", ("none", "strict"), "careful")) for arm in arms],
    # B1 (docs/review-dec-checks.md): the sponsor deletes failure receipts; central database vs ledger.
    "b1": [("tamper", arm, "careful", "proposed") for arm in ("central", "ledger")],
    # R2 adopted (docs/review-dec-checks.md, "R2 adopted"): the A3 cells for ours under R2; Beta does not co-sign.
    "r2": [("badmouth", arm, "all", "proposed") for arm in ("none_r2", "badmouth_r2")]
          + [("framing", "frame_r2", "all", "proposed")]
          + [("colluding", arm, "careful", "proposed") for arm in ("none_r2", "strict_r2")],
    # Runs of 3 Dec (docs/review-dec-checks.md, "Runs of 3 Dec"), in order of priority.
    "rule20": [(s, arm, att, m) for m in ("rule", "beta") for s, arms, att in
               (("badmouth", ("none", "badmouth"), "all"), ("framing", ("none", "frame"), "all"),
                ("colluding", ("none", "strict"), "careful")) for arm in arms],
    "dec3": [("default", "-_r2", a, "proposed") for a in SEVEN]
            + [("framing", arm, "all", "proposed") for arm in ("none_ops2_r2", "frame_rsu_ops2_r2")]
            + [("framing", arm, "all", "betanet") for arm in ("none_ops2", "frame_ops2")]
            + [("badmouth", "none_skew10_r2", "all", "proposed")],
    # Runs of 4 Dec (docs/review-dec-checks.md, "Runs of 4 Dec"), in order of priority: (1) clock offsets,
    # (2) operator count 3 and 4, (3) deletion under R2, (4) the two ablated models with dishonest requesters,
    # R2 on, (5) 10 operators.
    "dec4": [("badmouth", f"none_skew{ms}_r2", "all", "proposed") for ms in DEC4_SKEW_MS]
            + [("framing", arm, "all", "proposed") for n in DEC4_OPS for arm in (f"none_ops{n}_r2", f"frame_rsu_ops{n}_r2")]
            + [("framing", arm, "all", "betanet") for n in DEC4_OPS for arm in (f"none_ops{n}", f"frame_ops{n}")]
            + [("tamper", arm, "careful", "proposed") for arm in ("central_r2", "ledger_r2")]
            + [(s, arm, att, m) for m in ("nognn", "scalar") for s, arms, att in
               (("badmouth", ("none_r2", "badmouth_r2"), "all"), ("framing", ("none_r2", "frame_rsu_r2"), "all"),
                ("colluding", ("none_r2", "strict_r2"), "careful")) for arm in arms]
            + [("framing", arm, "all", "proposed") for arm in (f"none_ops{DEC4_OPS_LAST}_r2", f"frame_rsu_ops{DEC4_OPS_LAST}_r2")]
            + [("framing", arm, "all", "betanet") for arm in (f"none_ops{DEC4_OPS_LAST}", f"frame_ops{DEC4_OPS_LAST}")],
    # Runs of 7 Dec (docs/review-dec-checks.md, "Runs of 7 Dec"). FINAL = ours + R2 + relay check.
    # dec7core: (1) adaptive helper careful20: ours + R2, final, Beta; (2) final, honest requesters, 7 attackers;
    # (3) final in the three dishonest settings with the lying RSU.
    "dec7core": [("default", arm, "careful20", m) for arm, m in (("-_r2", "proposed"), ("-_r2_rc", "proposed"),
                                                                ("-", "betanet"))]
                + [("default", "-_r2_rc", a, "proposed") for a in SEVEN]
                + [(s, arm, att, "proposed") for s, arms, att in
                   (("badmouth", ("none_r2_rc", "badmouth_r2_rc"), "all"),
                    ("framing", ("none_r2_rc", "frame_rsu_r2_rc"), "all"),
                    ("colluding", ("none_r2_rc", "strict_r2_rc"), "careful")) for arm in arms],
    # dec7fresh: the confirmatory rerun on FRESH_SEEDS: final and Beta, honest requesters and the three settings.
    "dec7fresh": [("default", arm, a, m) for arm, m in (("-_r2_rc", "proposed"), ("-", "betanet")) for a in SEVEN]
                 + [(s, arm, att, "proposed") for s, arms, att in
                    (("badmouth", ("none_r2_rc", "badmouth_r2_rc"), "all"),
                     ("framing", ("none_r2_rc", "frame_rsu_r2_rc"), "all"),
                     ("colluding", ("none_r2_rc", "strict_r2_rc"), "careful")) for arm in arms]
                 + [(s, arm, att, "betanet") for s, arms, att in
                    (("badmouth", ("none", "badmouth"), "all"), ("framing", ("none", "frame"), "all"),
                     ("colluding", ("none", "strict"), "careful")) for arm in arms],
    # dec7more, in order of priority: deletion; adaptive framing (half the rival helpers); operator count 2, 3, 4
    # and clock offsets +-10 ms with the final design; ablations; attacker share; short stays.
    "dec7more": [("tamper", arm, "careful", "proposed") for arm in ("central_r2_rc", "ledger_r2_rc")]
                + [("framing", "frame_rsu_fs50_r2_rc", "all", "proposed"), ("framing", "frame_fs50", "all", "betanet")]
                + [("framing", arm, "all", "proposed") for n in (2, 3, 4)
                   for arm in (f"none_ops{n}_r2_rc", f"frame_rsu_ops{n}_r2_rc")]
                + [("framing", arm, "all", "betanet") for n in (3, 4) for arm in (f"none_ops{n}", f"frame_ops{n}")]
                + [("badmouth", "none_skew10_r2_rc", "all", "proposed")]
                + [("default", "-_r2_rc", a, m) for m in ("nognn", "scalar") for a in SEVEN]
                + [(s, "-_r2_rc", a, "proposed") for s in ("att10", "att40") for a in SEVEN]
                + [("shortstay", "-_r2_rc", a, m) for m in ("proposed", "local") for a in STAYTIME],
    "ablations": [("default", "-", a, m) for m in ("local", "nognn", "scalar") for a in SEVEN]
                 + [(s, "-", a, "local") for s in ("att10", "att40") for a in SEVEN]
                 + [("shortstay", "-", a, m) for m in ("proposed", "local") for a in STAYTIME]
                 + [("selective", "shared", a, "proposed") for a in SELECTIVE]
                 + [("selective", "operator", a, "operator") for a in SELECTIVE],
}


def frozen():
    return json.loads(FROZEN.read_text())


def cfg_for(setting, arm, attack, method, seed, horizon=EVAL_HORIZON):
    cfg = setting_cfg(setting, arm, attack, method)
    if method not in HEURISTICS:   # rules keep their Stage 2 margins (tuning plan s4)
        cfg = apply(cfg, frozen()[GATE_OF[method]])
    return replace(cfg.with_seed(seed), horizon_s=horizon)


def jobs_of(phase):
    return [(s, arm, a, m, ts) for s, arm, a, m in PHASES[phase]
            for ts in ((None,) if m in HEURISTICS else TRAIN_SEEDS[:NETWORKS[NETS_OF.get(m, m)]])]


def job(j, seeds=EVAL_SEEDS) -> list:
    import torch
    torch.set_num_threads(1)
    setting, arm, attack, method, ts = j
    net = None if method in HEURISTICS else load_net(method, ts)
    rows = []
    for seed in seeds:
        r = simulate(setting, arm, attack, method, cfg_for(setting, arm, attack, method, seed), net, seed, ts or 0)
        rows.append({"_key": key(j), "setting": setting, "arm": arm, "attack": attack, "method": method,
                     "train_seed": ts, "seed": seed,
                     "gate": None if method in HEURISTICS else frozen()[GATE_OF[method]], **r})
    return rows


def smoke_job(cell) -> str:
    import torch
    torch.set_num_threads(1)
    setting, arm, attack, method = cell
    seed, ts = EVAL_SEEDS[0], TRAIN_SEEDS[0]
    r = simulate(setting, arm, attack, method, cfg_for(setting, arm, attack, method, seed, horizon=120.0),
                 None if method in HEURISTICS else load_net(method, ts), seed, ts)
    return (f"{setting:10s} {arm:9s} {attack:12s} {method:9s} sc_jobs {r['steady_sc_jobs']:5.0f} "
            f"exp {100 * r['steady_sc_exposure']:5.2f} honest_below {r['honest_below']:.2f} "
            f"attacker_below {r['attacker_below']:.2f} fakes {r['fakes_blocked']:.0f}/{r['fakes_passed']:.0f} "
            f"framed {r.get('framed', 0):.0f}/{r.get('framed_rsu', 0):.0f} excl {r.get('excluded_car_operator', 0):.0f} "
            f"tamper {r.get('tamper_deleted', 0):.0f}/{r.get('tamper_detected', 0):.0f}/{r.get('tamper_omitted', 0):.0f} "
            f"filtered {r['ratings_filtered']:.0f} same/cross {r['honest_below_same']:.3f}/{r['honest_below_cross']:.3f}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    print("frozen gate:", json.dumps(frozen()), flush=True)
    if "--smoke" in sys.argv:
        cells = [c for p in args for c in PHASES[p]]
        with ProcessPoolExecutor(WORKERS) as ex:
            for line in ex.map(smoke_job, cells):
                print(" ", line, flush=True)
        sys.exit()
    for phase in args:
        out = OUT_OF.get(phase, OUT)
        done = {r["_key"] for r in map(json.loads, out.open())} if out.exists() else set()
        jobs = [j for j in jobs_of(phase) if key(j) not in done]
        seeds = PHASE_SEEDS.get(phase, EVAL_SEEDS)
        print(f"{phase}: {len(jobs)} jobs ({len(jobs) * len(seeds)} runs)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(job, j, seeds): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                with out.open("a") as o:
                    for r in f.result():
                        o.write(json.dumps(r) + "\n")
                print(f"  {phase} {i}/{len(jobs)} done {futs[f]}, {(time.time() - t0) / 60:.0f} min", flush=True)
        print(f"{phase}: finished", flush=True)
    print("all done", flush=True)
