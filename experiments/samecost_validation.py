"""Same-cost comparison on validation, from the gate tuning sweep (docs/tuning-plan.md section 6.1).
Descriptive only.   python -m experiments.samecost_validation"""
import json
from pathlib import Path
from experiments.tune_gate import CONFIGS, OUT, name, per_net

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "results" / "samecost_validation.txt"
chosen = json.loads((ROOT / "results" / "gate_tuning.json").read_text())
rows = [json.loads(l) for l in OUT.open()]
KS = ("pass", "no_record", "violation", "flagged", "below_floor")


def points(m):
    return {name(c): (per_net(rows, m, name(c), "failed"), per_net(rows, m, name(c), "exposure")) for c in CONFIGS[m]}


def frontier(pts):
    f = [p for p in pts.values() if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in pts.values())]
    return sorted(set(f))


def at(front, F):
    for (f1, e1), (f2, e2) in zip(front, front[1:]):
        if f1 <= F <= f2:
            return e1 + (e2 - e1) * (F - f1) / (f2 - f1) if f2 > f1 else min(e1, e2)
    return front[0][1] if len(front) == 1 and abs(front[0][0] - F) < 1e-9 else None


def gate(m, cname, who):
    rs = [r for r in rows if r["method"] == m and r["config"] == cname]
    tot = sum(r[f"{who}_{k}"] for r in rs for k in KS)
    return 100 * sum(r[f"{who}_pass"] for r in rs) / tot


lines = ["Same-cost comparison, validation (5 networks x 5 seeds, training-mix attackers). Descriptive.", ""]
P = {m: points(m) for m in CONFIGS}
F = {m: frontier(P[m]) for m in CONFIGS}
for m in CONFIGS:
    lines.append(f"{m} frontier (urgent failed, to attackers): " + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in F[m]))
lines.append("")
for m, other in (("proposed", "betanet"), ("betanet", "proposed")):
    Fm, Em = P[m][name(chosen[m])]
    e = at(F[other], Fm)
    lines.append(f"at {m}'s chosen urgent failed {Fm:.2f}: {m} to attackers {Em:.2f}, {other} "
                 + (f"{e:.2f}" if e is not None else "outside its frontier (not reported)"))
lines += ["", "Gate filtering (% of checks passing the urgent gate):",
          f"{'config':24s}{'ours honest':>12s}{'ours attackers':>16s}{'Beta honest':>13s}{'Beta attackers':>16s}"]
for c in CONFIGS["proposed"][:8]:
    n = name(c)
    lines.append(f"{n:24s}{gate('proposed', n, 'honest'):12.1f}{gate('proposed', n, 'attacker'):16.1f}"
                 f"{gate('betanet', n, 'honest'):13.1f}{gate('betanet', n, 'attacker'):16.1f}")
REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
