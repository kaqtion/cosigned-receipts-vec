"""Phase 5b: does a node's record following it to a new RSU actually buy anything? (D-29)

Contribution #3 - portable reputation - was recorded as a null in D-23/D-24, measured with one
global evidence stream per node. Class segmentation (D-28) makes evidence roughly three times
scarcer, which is the regime where a shared ledger should matter most, and `ledger.update_trust`
pre-registered exactly that hypothesis before segmentation existed.

Does segmentation AMPLIFY the shared ledger's value, or does the ledger just help?

Two different claims, and keeping them apart is the point of this script. The second is a main
effect; the first is an interaction, and an interaction has to be tested as one - comparing two
confidence intervals by eye is the same error as counting signs (D-24), and it is the error the
first reading of this table actually made. Difference-in-differences, paired on seed.

Run:  python -u -m experiments.phase5b_portable
"""
import statistics
from dataclasses import replace
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from verisched.config import SimConfig
from verisched.enums import Criticality
from verisched.env import Simulation

DEV = (11, 12, 13, 14, 15)
FRESH = (77003, 77017, 77023, 77029, 77041, 77047, 77053)
SC = Criticality.SAFETY_CRITICAL
T = {5: 2.776, 7: 2.447}

def one(job):
    mode, seg, seed = job
    cfg = replace(SimConfig(), horizon_s=90.0, seed=seed)
    cfg = cfg.with_zones(n_zones=3, move_probability=0.5, trust_mode=mode)
    cfg = cfg.with_probes(True, rate_per_zone=6.0).with_class_segmented_trust(seg)
    res = Simulation(cfg, policy_name="trust_threshold").run()
    sc = res.per_class[SC]
    return {"mode": mode, "seg": seg, "seed": seed, "miss": sc.deadline_miss_rate,
            "exposure": res.safety_critical_exposure, "onboard": sc.local_fallback_rate}

def interval(d, n):
    mu = statistics.fmean(d); h = T[n]*statistics.stdev(d)/n**0.5
    return mu, h, (mu-h)*(mu+h) > 0

def analyse(name, seeds):
    jobs = [(m, s, seed) for m in ("shared","local") for s in (False,True) for seed in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(one, jobs))
    by = {}
    for r in rows: by[(r["mode"], r["seg"], r["seed"])] = r
    n = len(seeds)
    print(f"\n{name} ({n} seeds)")
    for k, f in (("miss",".1%"), ("exposure",".2%"), ("onboard",".1%")):
        # main effect of sharing, within each segmentation setting
        for seg in (False, True):
            d = [by[("shared",seg,s)][k] - by[("local",seg,s)][k] for s in seeds]
            mu, h, sig = interval(d, n)
            print(f"  shared-local, segmentation {'ON ':<3}" if seg else
                  f"  shared-local, segmentation {'OFF':<3}", end="")
            print(f"  {k:<9}{mu:+{f}}  [{mu-h:+{f}}, {mu+h:+{f}}]"
                  f"{'' if sig else '  (includes 0)'}")
        # interaction: is the benefit of sharing LARGER when segmented?
        d = [(by[("shared",True,s)][k] - by[("local",True,s)][k])
             - (by[("shared",False,s)][k] - by[("local",False,s)][k]) for s in seeds]
        mu, h, sig = interval(d, n)
        print(f"    -> interaction (does segmentation amplify it?)  {k:<9}"
              f"{mu:+{f}}  [{mu-h:+{f}}, {mu+h:+{f}}]"
              f"{'  SIGNIFICANT' if sig else '  (includes 0)'}")
        print()

if __name__ == "__main__":
    analyse("development seeds", DEV)
    analyse("HELD-OUT seeds", FRESH)
