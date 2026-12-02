"""Gate tuning for ours and Beta inside our scheduler, on validation seeds (docs/tuning-plan.md).

Fixed before running (26 Nov 2026). Validation: the 07:30-08:00 training window, seeds 141000-145000
(the rule's tuning seeds; clear of training 124000-133119 and test 87011-87049), the training mix of
attackers, the first 5 saved Stage 2 networks of each method. Test-time only: the networks keep
seeing the trained floors (SimConfig.feature_floors); the gate, the attackers and the measures use
the tuned ones. 10 configurations per method; no-trust on the same networks and seeds as reference.

Choosing (each method separately): a configuration qualifies if its urgent exposure is at most
E_notrust - KEEP * (E_notrust - E_current); among those, the fewest urgent failures (missed + wrong),
ties within 0.05 points to the lower exposure. Unit: one network averaged over its 5 seeds.

Run:  python -u -m experiments.tune_gate             # runs (resumes), then reports
      python -u -m experiments.tune_gate --report
      python -u -m experiments.tune_gate --smoke     # one short run per configuration, not a result
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON, WARMUP, windows
from experiments.step2 import Step2Simulation
from experiments.step2_main import TRAIN_SEEDS, learned_policy, load_net, setting_cfg
from verisched.enums import Criticality
from verisched.policy import CandidateView, eligible_candidates
from verisched.tasks import Task
from verisched.traces import LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "gate_tuning_runs.jsonl"
CHOSEN = ROOT / "results" / "gate_tuning.json"
FIG = ROOT / "results" / "figures" / "gate_tradeoff_validation.png"
VAL_SEEDS = (141000, 142000, 143000, 144000, 145000)
NETS = TRAIN_SEEDS[:5]
KEEP = 0.75
WORKERS = 10
SC, EFF = Criticality.SAFETY_CRITICAL, Criticality.EFFICIENCY

SHARED = [{"sc": f, "fallback": fb} for f in (0.60, 0.55, 0.50, 0.45) for fb in (False, True)]
CONFIGS = {
    "proposed": SHARED + [{"sc": 0.60, "fallback": False, "eff": 0.25},
                          {"sc": 0.60, "fallback": False, "eff": 0.45}],
    "betanet": SHARED + [{"sc": 0.60, "fallback": False, "alpha_mass": 0.005},
                         {"sc": 0.60, "fallback": False, "alpha_mass": 0.02}],
}
CURRENT = {"sc": 0.60, "fallback": False}


def name(conf: dict) -> str:
    s = f"sc{conf['sc']:.2f}" + ("+fb" if conf["fallback"] else "")
    if "eff" in conf:
        s += f" eff{conf['eff']:.2f}"
    if "alpha_mass" in conf:
        s += f" forget{conf['alpha_mass']}"
    return s


def apply(cfg, conf: dict):
    """The tuned gate on a world; the network is shown the floors it was trained with."""
    trained = tuple((c.value, cfg.tasks.classes[c].trust_floor) for c in Criticality)
    classes = dict(cfg.tasks.classes)
    classes[SC] = replace(classes[SC], trust_floor=conf["sc"])
    if "eff" in conf:
        classes[EFF] = replace(classes[EFF], trust_floor=conf["eff"])
    cfg = replace(cfg, tasks=replace(cfg.tasks, classes=classes), feature_floors=trained,
                  urgent_fallback_min=3 if conf["fallback"] else 0, urgent_fallback_margin=0.10)
    if "alpha_mass" in conf:
        cfg = replace(cfg, trust=replace(cfg.trust, alpha_mass=conf["alpha_mass"]))
    return cfg


class ReasonSim(Step2Simulation):
    """Every 10 s of steady state, why each helper present would be refused an urgent job."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.reasons = {(h, r): 0 for h in ("honest", "attacker")
                        for r in ("pass", "no_record", "violation", "flagged", "below_floor")}
        self._next_reason = WARMUP

    def _check_migrations(self, now: float) -> None:
        super()._check_migrations(now)
        if now < self._next_reason or not self.cfg.ledger.enabled:
            return
        self._next_reason += 10.0
        spec = self.cfg.tasks.classes[SC]
        probe = Task(task_id="reason-check", vehicle_id="", criticality=SC, created_at=now,
                     deadline_s=spec.deadline_s, compute_mcycles=spec.compute_mcycles,
                     input_mb=spec.input_mb, result_mb=spec.result_mb)
        for zone in self.zones:
            views = {node.node_id: CandidateView(
                node_id=node.node_id, advert=node._last_advert,
                trust=zone.ledger.read_trust(node.node_id, SC), predicted_contact_s=float("inf"),
                dispute_flagged=zone.ledger.read_dispute_flag(node.node_id))
                for node in zone.pop.active.values()}
            passed = {v.node_id for v in eligible_candidates(probe, list(views.values()), self.cfg)}
            for node in zone.pop.active.values():
                if node.static:
                    continue
                view = views[node.node_id]
                who = "attacker" if node.is_malicious else "honest"
                if node.node_id in passed:
                    r = "pass"
                elif view.dispute_flagged and (self.cfg.disputes.detector_enabled
                                               or self.cfg.disputes.urgent_detector):
                    r = "flagged"
                elif view.trust is None:
                    r = "no_record"
                elif view.violations > 0:
                    r = "violation"
                else:
                    r = "below_floor"
                self.reasons[(who, r)] += 1


def job(j) -> list:
    import torch
    torch.set_num_threads(1)
    method, cname, train_seed, horizon = j
    conf = None if method == "notrust" else {name(c): c for c in CONFIGS[method]}[cname]
    net = load_net(method, train_seed)
    rows = []
    for seed in (VAL_SEEDS if horizon is None else VAL_SEEDS[:1]):
        cfg = setting_cfg("default", "-", "mix", method, window=LUST_TRAIN)
        if conf is not None:
            cfg = apply(cfg, conf)
        cfg = replace(cfg.with_seed(seed), horizon_s=horizon or EVAL_HORIZON)
        sim = ReasonSim(cfg, policy=learned_policy(cfg, net, seed + train_seed))
        sim.run()
        w = windows(sim.task_log)
        rows.append({"method": method, "config": cname, "train_seed": train_seed, "seed": seed,
                     "exposure": w["steady_sc_exposure"], "miss": w["steady_sc_miss"],
                     "failed": w["steady_sc_miss"] + w["steady_sc_wrong"],
                     "all_miss": w["steady_all_miss"], **sim.honest_outcomes(),
                     **{f"{h}_{r}": v for (h, r), v in sim.reasons.items()}})
    return rows


def all_jobs():
    jobs = [(m, name(c), s, None) for m, cs in CONFIGS.items() for c in cs for s in NETS]
    return jobs + [("notrust", "notrust", s, None) for s in NETS]


def per_net(rows, method, cname, k):
    d = {}
    for r in rows:
        if r["method"] == method and r["config"] == cname:
            d.setdefault(r["train_seed"], []).append(100 * r[k])
    assert d and all(len(v) == len(VAL_SEEDS) for v in d.values()), (method, cname, k)
    return statistics.fmean(statistics.fmean(v) for v in d.values())


def choose(rows, method) -> tuple:
    e_nt = per_net(rows, "notrust", "notrust", "exposure")
    cur = name(CURRENT)
    limit = e_nt - KEEP * (e_nt - per_net(rows, method, cur, "exposure"))
    stats = {name(c): (per_net(rows, method, name(c), "exposure"), per_net(rows, method, name(c), "failed"))
             for c in CONFIGS[method]}
    ok = {n: v for n, v in stats.items() if v[0] <= limit + 1e-12}
    best = min(v[1] for v in ok.values())
    tied = [n for n, v in ok.items() if v[1] <= best + 0.05]
    pick = min(tied, key=lambda n: stats[n][0])
    if stats[pick][1] >= stats[cur][1]:
        pick = cur
    return pick, limit, e_nt, stats


def report(rows) -> None:
    lines = []
    out = {}
    for method in CONFIGS:
        pick, limit, e_nt, stats = choose(rows, method)
        out[method] = next(c for c in CONFIGS[method] if name(c) == pick)
        lines.append(f"\n=== {method}: validation, mean over {len(NETS)} networks x {len(VAL_SEEDS)} seeds ===")
        lines.append(f"no-trust exposure {e_nt:.2f}%; qualifying limit (keep {KEEP:.0%} of the advantage) {limit:.2f}%")
        lines.append(f"{'config':24s}{'to attackers %':>15s}{'failed %':>10s}{'missed %':>10s}{'all missed %':>14s}"
                     f"{'honest refused':>16s}{'refused: below / no rec / viol / flag (% of honest checks)':>62s}")
        for c in CONFIGS[method]:
            n = name(c)
            rs = [r for r in rows if r["method"] == method and r["config"] == n]
            tot = sum(sum(r[f"honest_{k}"] for k in ("pass", "no_record", "violation", "flagged", "below_floor")) for r in rs) or 1
            why = " / ".join(f"{100 * sum(r[f'honest_{k}'] for r in rs) / tot:5.1f}"
                             for k in ("below_floor", "no_record", "violation", "flagged"))
            mark = " <- chosen" if n == pick else (" (current)" if n == name(CURRENT) else "")
            lines.append(f"{n:24s}{stats[n][0]:15.2f}{stats[n][1]:10.2f}{per_net(rows, method, n, 'miss'):10.2f}"
                         f"{per_net(rows, method, n, 'all_miss'):14.2f}{per_net(rows, method, n, 'honest_below'):16.1f}"
                         f"{why:>62s}{'' if stats[n][0] <= limit + 1e-12 else '  (over limit)'}{mark}")
    print("\n".join(lines))
    (ROOT / "results" / "gate_tuning_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    CHOSEN.write_text(json.dumps(out, indent=1) + "\n")
    figure(rows, out)


def figure(rows, chosen) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style = {"proposed": ("#2a6fdb", "o", "ours"), "betanet": ("#d9822b", "s", "Beta in our scheduler")}
    for method, (col, mk, lab) in style.items():
        pts = [(per_net(rows, method, name(c), "exposure"), per_net(rows, method, name(c), "miss"), name(c))
               for c in CONFIGS[method]]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=40, color=col, marker=mk, label=lab, zorder=3)
        for x, y, n in pts:
            if n == name(CURRENT):
                ax.scatter([x], [y], s=150, facecolors="none", edgecolors=col, linewidths=1.5, zorder=4)
                ax.annotate("current", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#444")
            if n == name(chosen[method]):
                ax.scatter([x], [y], s=170, marker="*", color=col, edgecolors="white", zorder=5)
                ax.annotate("chosen", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8, color="#444")
    ax.axvline(per_net(rows, "notrust", "notrust", "exposure"), color="#999", lw=1, ls="--")
    ax.annotate("no-trust", (per_net(rows, "notrust", "notrust", "exposure"), ax.get_ylim()[1]),
                textcoords="offset points", xytext=(-4, -12), ha="right", fontsize=8, color="#666")
    ax.set_xlabel("Urgent jobs sent to attackers (%)")
    ax.set_ylabel("Urgent deadlines missed (%)")
    ax.set_title("Gate settings on validation seeds", fontsize=11)
    ax.grid(True, color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG, dpi=200)
    print(f"figure: {FIG}")


def smoke() -> None:
    jobs = [(m, name(c), NETS[0], 60.0) for m, cs in CONFIGS.items() for c in cs] + [("notrust", "notrust", NETS[0], 60.0)]
    with ProcessPoolExecutor(WORKERS) as ex:
        for j, rows in zip(jobs, ex.map(job, jobs)):
            r = rows[0]
            print(f"  {j[0]:9s} {j[1]:24s} pass {r['honest_pass']:4d}/{r['honest_pass'] + r['honest_below_floor'] + r['honest_no_record'] + r['honest_violation'] + r['honest_flagged']:4d} honest checks")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke()
        sys.exit()
    if "--report" not in sys.argv:
        done = set()
        if OUT.exists():
            done = {(r["method"], r["config"], r["train_seed"]) for r in map(json.loads, OUT.open())}
        jobs = [j for j in all_jobs() if j[:3] not in done]
        print(f"  {len(jobs)} jobs ({len(jobs) * len(VAL_SEEDS)} runs)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(job, j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                with OUT.open("a") as o:
                    for r in f.result():
                        o.write(json.dumps(r) + "\n")
                print(f"  {i}/{len(jobs)} done ({futs[f][:3]}), {(time.time() - t0) / 60:.0f} min", flush=True)
    if "--runs-only" in sys.argv:
        # The keep-advantage limit is confirmed before the report is opened (docs/tuning-plan.md, 3.2).
        print("  runs saved; report not opened (python -m experiments.tune_gate --report)", flush=True)
        sys.exit()
    report([json.loads(l) for l in OUT.open()])
