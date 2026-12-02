"""Why does Beta send 6.24% of urgent jobs to the obvious attacker, when no-trust sends 0.02% and
the rule 0.12%? (supervisor, email 7, point 2). Find the cause, then fix Beta's selection on the
training window only, then re-check how many networks the claim against Beta needs.

Fixed before running (11 Nov 2026):

  Part A - diagnose. Training window 07:30-08:00, seeds 141000-145000 (none a test seed), the
           obvious attacker alone, 300 s. Arms:
             beta-claim   Beta, trust threshold, survivors ranked by their claim (as now, margin 0.20)
             beta-ranked  Beta, trust threshold, survivors ranked by reputation (margin 0.20)
             mct          no trust, fastest claim
             rule         our trust, trust threshold, ranked by claim (margin 0.05)
           For every urgent job a Beta arm sends to an attacker: the attacker's trust at the
           choice, whether it held the fastest claim, whether it cleared the bar; and every
           attacker's on-time / late record by job class.
           Hypotheses: (H1) the obvious attacker earns good ratings on jobs with loose deadlines,
           because Beta rates only "back on time" and never compares claim with delivery; (H2) once
           over the bar it wins urgent jobs on its exaggerated claim.
           Bug check: an urgent job that reaches an attacker below the bar while some helper
           cleared it means the gate is broken. If that happens, stop: Parts B and C do not run.

  Part B - choose Beta's selection on the training window, as experiments/tune_rule.py: the
           training mix, the same seeds, margins 0 to 0.30, criterion the fewest urgent jobs that
           failed the car (misses plus wrong), ties within 0.05 points to the smaller exposure.
           beta-ranked is tuned here; beta-claim's tuning is the one already run
           (results/rule_tuning_runs.jsonl). The variant with fewer urgent failures at its best
           margin is the Beta baseline from now on (ties within 0.05 to the smaller exposure).
           Written to results/rule_tuning.json as "beta" (margin) and "beta_policy".

  Part C - re-size. If the choice changed, the chosen Beta is re-tested in the Stage 2 default
           setting (7 attackers, test seeds) and the networks the claim against it needs are
           recomputed from the sizing pilot's networks, with the pilot's rule (5 of 7 attackers,
           2 of them unseen; Holm worst case). The old Beta rows are kept, not overwritten.

Run:  python -u -m experiments.check_beta
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.phase15_lust_all import EVAL_HORIZON, windows
from experiments.step2 import Step2Simulation, beta
from experiments.step2_main import TUNING, design, eval_job, world
from verisched.traces import LUST_TRAIN

ROOT = Path(__file__).resolve().parent.parent
OUT_A = ROOT / "results" / "check_beta_diagnose.jsonl"
OUT_B = ROOT / "results" / "check_beta_tuning.jsonl"
OUT_C = ROOT / "results" / "check_beta_default.jsonl"
TUNE_RUNS = ROOT / "results" / "rule_tuning_runs.jsonl"
SEEDS = (141000, 142000, 143000, 144000, 145000)
MARGINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
WORKERS = 10
ARMS = {"beta-claim": ("trust_threshold", True, 0.20), "beta-ranked": ("trust_ranked", True, 0.20),
        "mct": ("mct", False, 0.10), "rule": ("trust_threshold", False, 0.05)}


class DiagSim(Step2Simulation):
    """Records, per decided task, what the chosen helper looked like, and per finished task who
    did it and how it ended."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.decisions = {}
        self.finished = []
        for zone in self.zones:
            zone.policy.select = self._wrap(zone.policy)

    def _wrap(self, policy):
        inner = policy.select
        cfg = self.cfg

        def select(task, candidates, now, context=None):
            chosen = inner(task, candidates, now, context)
            if chosen is not None and candidates:
                spec = cfg.tasks.classes[task.criticality]
                trust = chosen.weighted_trust(spec.trust_weights, cfg.trust.prior)
                fastest = min(c.estimated_completion_s(task) for c in candidates)
                bar = spec.trust_floor + getattr(policy, "margin", 0.0)
                cleared = [c for c in candidates
                           if c.weighted_trust(spec.trust_weights, cfg.trust.prior) >= bar]
                self.decisions[task.task_id] = dict(
                    trust=trust, bar=bar, above=trust >= bar, any_above=bool(cleared),
                    fastest=chosen.estimated_completion_s(task) <= fastest + 1e-9,
                    n=len(candidates))
            return chosen
        return select

    def _finish_task(self, flight, outcome, response_s):
        meta = self._meta.get(flight.task.task_id)
        self.finished.append(dict(t=flight.task.created_at, cls=flight.task.criticality.value,
                                  outcome=outcome.value, node=flight.node_id,
                                  malicious=bool(meta and meta.malicious_seen),
                                  local=flight.local, **self.decisions.get(flight.task.task_id, {})))
        super()._finish_task(flight, outcome, response_s)


def diagnose(job) -> dict:
    arm, seed = job
    policy, is_beta, margin = ARMS[arm]
    cfg = design(world("obvious", LUST_TRAIN, True))
    if is_beta:
        cfg = beta(cfg)
    cfg = replace(cfg, rule_margin=margin, horizon_s=EVAL_HORIZON).with_seed(seed)
    sim = DiagSim(cfg, policy_name=policy)
    sim.run()
    w = windows(sim.task_log)
    sc = [f for f in sim.finished if f["cls"] == "safety_critical" and f["t"] >= 60.0]
    bad = [f for f in sc if f["malicious"] and not f["local"]]
    record = Counter()
    for f in sim.finished:
        if f["malicious"] and not f["local"]:
            record[(f["cls"], f["outcome"])] += 1
    return {"arm": arm, "seed": seed, "exposure": w["steady_sc_exposure"], "miss": w["steady_sc_miss"],
            "failed": w["steady_sc_miss"] + w["steady_sc_wrong"], "all_miss": w["steady_all_miss"],
            "to_attacker": len(bad),
            "to_attacker_fastest": sum(bool(f.get("fastest")) for f in bad),
            "to_attacker_above": sum(bool(f.get("above")) for f in bad),
            "gate_broken": sum(1 for f in bad if "above" in f and not f["above"] and f["any_above"]),
            "attacker_trust": [round(f["trust"], 3) for f in bad if "trust" in f],
            "attacker_record": {f"{c}|{o}": n for (c, o), n in record.items()}}


def tune(job) -> dict:
    margin, seed = job
    cfg = beta(design(world("mix", LUST_TRAIN, True)))
    cfg = replace(cfg, rule_margin=margin, horizon_s=EVAL_HORIZON).with_seed(seed)
    sim = Step2Simulation(cfg, policy_name="trust_ranked")
    sim.run()
    w = windows(sim.task_log)
    return {"method": "beta-ranked", "margin": margin, "seed": seed,
            "failed": w["steady_sc_miss"] + w["steady_sc_wrong"],
            "exposure": w["steady_sc_exposure"], "miss": w["steady_sc_miss"],
            "all_miss": w["steady_all_miss"]}


def table(rows, label):
    out = []
    print(f"  {label}: margin  urgent failed  urgent to attackers  all missed (%, mean of 5 seeds)")
    for g in MARGINS:
        rs = [r for r in rows if r["margin"] == g]
        f, e, a = (100 * statistics.fmean(r[k] for r in rs) for k in ("failed", "exposure", "all_miss"))
        out.append((g, f, e))
        print(f"    {g:4.2f}   {f:6.2f}   {e:6.2f}   {a:6.2f}")
    best = min(f for _, f, _ in out)
    return min((t for t in out if t[1] <= best + 0.05), key=lambda t: (t[2], t[0]))


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(diagnose, [(a, s) for a in ARMS for s in SEEDS]))
    OUT_A.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("== Part A: the obvious attacker alone, training window (steady state, %, mean of 5 seeds)")
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        n = sum(r["to_attacker"] for r in rs)
        print(f"  {arm:12s} to attackers {100 * statistics.fmean(r['exposure'] for r in rs):6.2f}  "
              f"urgent missed {100 * statistics.fmean(r['miss'] for r in rs):6.2f}  "
              f"all missed {100 * statistics.fmean(r['all_miss'] for r in rs):6.2f}")
        if arm.startswith("beta") or arm == "rule":
            trusts = [t for r in rs for t in r["attacker_trust"]]
            print(f"      urgent jobs to attackers: {n}; with the fastest claim {sum(r['to_attacker_fastest'] for r in rs)}; "
                  f"above the bar {sum(r['to_attacker_above'] for r in rs)}; gate broken {sum(r['gate_broken'] for r in rs)}")
            if trusts:
                print(f"      attacker trust when chosen: median {statistics.median(trusts):.3f}, "
                      f"min {min(trusts):.3f}, max {max(trusts):.3f}")
            rec = defaultdict(int)
            for r in rs:
                for k, v in r["attacker_record"].items():
                    rec[k] += v
            for cls in sorted({k.split('|')[0] for k in rec}):
                parts = ", ".join(f"{k.split('|')[1]} {v}" for k, v in sorted(rec.items()) if k.startswith(cls + "|"))
                print(f"      attacker jobs, {cls}: {parts}")
    if sum(r["gate_broken"] for r in rows):
        print("\n  STOP: an urgent job reached an attacker below the bar while another helper cleared it. "
              "The gate is broken; Parts B and C do not run.")
        return

    print("\n== Part B: Beta's selection, tuned on the training window")
    with ProcessPoolExecutor(WORKERS) as ex:
        tuned = list(ex.map(tune, [(g, s) for g in MARGINS for s in SEEDS]))
    OUT_B.write_text("".join(json.dumps(r) + "\n" for r in tuned))
    old = [json.loads(l) for l in TUNE_RUNS.open() if json.loads(l)["method"] == "beta"]
    g_c, f_c, e_c = table(old, "beta-claim (already run)")
    g_r, f_r, e_r = table(tuned, "beta-ranked")
    if abs(f_r - f_c) <= 0.05:
        pick = "trust_ranked" if e_r < e_c else "trust_threshold"
    else:
        pick = "trust_ranked" if f_r < f_c else "trust_threshold"
    margin = g_r if pick == "trust_ranked" else g_c
    print(f"  beta-claim best: margin {g_c:.2f}, failed {f_c:.2f}%, to attackers {e_c:.2f}%")
    print(f"  beta-ranked best: margin {g_r:.2f}, failed {f_r:.2f}%, to attackers {e_r:.2f}%")
    tuning = json.loads(TUNING.read_text())
    changed = pick != tuning.get("beta_policy", "trust_threshold") or margin != tuning["beta"]
    tuning.update({"beta": margin, "beta_policy": pick})
    TUNING.write_text(json.dumps(tuning))
    print(f"  -> Beta from now on: {pick}, margin {margin:.2f}; wrote {TUNING}")

    if not changed:
        print("\n  Part C: Beta unchanged, the pilot's sizing against it stands.")
        return
    print("\n== Part C: the chosen Beta in the Stage 2 default setting (test seeds)")
    from experiments.step2 import SEVEN
    with ProcessPoolExecutor(WORKERS) as ex:
        new = [r for rs in ex.map(eval_job, [("default", "-", a, "beta", None) for a in SEVEN]) for r in rs]
    OUT_C.write_text("".join(json.dumps(r) + "\n" for r in new))
    resize(new)


def resize(new) -> None:
    import experiments.pilot_sizing as ps
    pilot = [json.loads(l) for l in ps.OUT.open()]
    rows = [r for r in pilot if r["method"] != "beta"] + new
    old = {a: statistics.fmean(ps.per_net(pilot, "beta", a, "steady_sc_exposure").values()) for a in ps.SEVEN}
    per_attack = {}
    for att in ps.SEVEN:
        d, s, n = ps.needed(rows, "beta", att)
        per_attack[att] = n
        ours = statistics.fmean(ps.per_net(rows, "proposed", att, "steady_sc_exposure").values())
        print(f"    {att:13s} ours {ours:6.2f}  Beta before {old[att]:6.2f}  Beta now {ours + d:6.2f}  "
              f"gap {d:+6.2f}  sd {s:5.2f}  n {n}{'  (unseen)' if att in ps.UNSEEN else ''}")
    n = ps.claim_n(per_attack)
    print(f"  -> the claim against Beta needs {n} networks "
          f"({'within' if n <= 20 else 'above'} the rule's 20; Stage 2 uses max(10, every comparator's n))")


if __name__ == "__main__":
    main()
