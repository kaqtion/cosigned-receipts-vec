# Gate tuning for ours and Beta inside our scheduler (fixed 26 Nov 2026, before any tuning run)

Asked by ma'am (26 Nov reply, point 1). The urgent-deadline gap against Beta inside our scheduler (2.84% vs
1.34% missed) comes from our stricter urgent gate: about 11 helpers pass it on average against about 16 for
Beta (Section 6 rerun, `results/miss_check_report.txt`). Both methods are tuned with the same budget on
validation seeds. Both configurations are then frozen and committed, and the Stage 2 test seeds are rerun
once. Whatever comes out is reported.

## 1. Validation seeds (separate from test)

| | Seeds | Traffic window |
|---|---|---|
| Training episodes | 124000-133119 (network seed + iteration 0-119) | 07:30-08:00 |
| **Validation (this tuning)** | **141000, 142000, 143000, 144000, 145000** | **07:30-08:00** |
| Test (Stage 2) | 87011, 87013, 87037, 87041, 87049 | 08:00-08:30 |

The validation seeds already exist: they were used to tune the rule's and plain Beta's margins
(`experiments/tune_rule.py`, 6 Nov). They overlap neither the training nor the test seeds.

**Attackers on validation:** the training mix only (obvious, subtle, camouflaged, on-off). The three unseen
attackers (careful, delayed, manipulation) stay unseen until the test rerun.

**Networks:** the saved Stage 2 networks, the first 5 of each method (124000-128000). Test-time tuning only:
nothing is retrained. This applies equally to both methods.

**What sees which floor.** Each class's floor is one of the network's inputs, and so is the share of helpers
above the urgent floor. The networks were trained with 0.60. Moving the floor would feed them values they never
saw, so they keep being shown the trained floors (`SimConfig.feature_floors`).

The tuned floor is used by:
- the gate;
- the attackers that react to the floor (worst case for the tuning: they know the real gate);
- every measure.

**Pool-based checks.** The honest-refused measure and the refusal reasons judge each zone's whole pool at once.
Judging one helper at a time would wrongly trigger the fallback. With the fallback off, both give the same
answer. A rerun of every Stage 2 cell confirms the code changes leave the stored rows unchanged
(`experiments/check_beta_fix.py`).

## 2. What is tuned: 10 configurations per method (equal budget)

**Small-pool fallback** (new, off unless stated): for an urgent job, if fewer than 3 helpers pass the urgent
floor, the gate also admits helpers up to 0.10 below the floor. It never admits a helper that has:
- a permanent bar (violation),
- a dispute flag (ours only, since only ours has the detector),
- no record at all.

Shared grid for both methods, 8 configurations:

| | fallback off | fallback on |
|---|---|---|
| urgent floor 0.60 (current) | **current setting** | x |
| urgent floor 0.55 | x | x |
| urgent floor 0.50 | x | x |
| urgent floor 0.45 | x | x |

Two more configurations of each method's own parameters, at urgent floor 0.60 with fallback off:
- **Ours:** efficiency-class floor 0.25 and 0.45 (current 0.35). The per-class floors already exist; this
  tunes the second class separately.
- **Beta inside our scheduler:** Beta forgetting rate half and double the current one (alpha_mass 0.005 and
  0.02; current 0.01).

Per-class floors: urgent, efficiency and best effort already have separate floors (0.60, 0.35, 0). The
urgent floor is the one swept.

**Runs:** 10 configurations × 2 methods × 5 networks × 5 validation seeds = 500 runs. No-trust on the same
networks and seeds (25 runs) gives the reference for rule 2 below. Total 525 runs, about 5-6 h.

Logged per run: the Stage 2 measures, plus the reason each refused helper was refused at urgent decisions
(no record, below floor, violation, dispute flag).

## 3. Choosing the operating point (applied to each method separately, on validation only)

1. **Unit:** one network, averaged over its 5 validation seeds. Values are the mean over the 5 networks.
2. **Exposure limit.** A configuration qualifies if it keeps at least **75%** of the method's current exposure
   advantage over no-trust:
   `exposure <= E_notrust - 0.75 * (E_notrust - E_current)`,
   where exposure is urgent jobs sent to attackers.
   The 75% is our reading of "keeps most of the exposure advantage". It is the one number ma'am may want to
   change, and it must be confirmed before the results are opened.
3. **Pick.** Among qualifying configurations, take the one with the fewest urgent failures (missed + wrong).
   Ties within 0.05 points go to the lower exposure. This tie rule is the same as in `tune_rule.py`.
4. **No improvement.** If no configuration beats the current one on urgent failures, the current
   configuration stays.

**Trade-off figure:** urgent misses (y) against urgent exposure (x), one point per configuration, both
methods, with the current and chosen points marked. Validation first; the frozen configurations are added
after the test rerun.

## 4. After choosing

1. Write both chosen configurations to `results/gate_tuning.json`. Copy it to `experiments/gate_frozen.json`
   (`results/` is not tracked by git) and commit, before any test run. The test reruns read the frozen file.
2. Rerun the Stage 2 test seeds once with the frozen configurations, in this order:

| # | What | Runs | Time |
|---|---|---|---|
| 1 | Default: ours and Beta inside our scheduler, 7 attackers, 10 networks, 5 seeds | 700 | about 7 h |
| 2 | Dishonest requesters (A3) on the frozen configurations | 650 | about 6.5 h |
| 3 | 10% and 40% attackers: ours and Beta inside our scheduler | 1,400 | about 14 h |
| 4 | Cells that share our gate: per-RSU (default, 10%, 40%); no-GNN and scalar trust (default); ours and per-RSU in short stays; ours and per-operator in selective | about 1,500 | about 15 h |

3. Cells that don't use the tuned gate keep their Stage 2 rows: no-trust, the rule, plain Beta, MCT. The rule
   and plain Beta keep the margins tuned on 6 Nov.
4. The analysis is the same as Stage 2 (`experiments/step2_report.py`), with urgent failures beside
   exposure.

## 5. Limits

- **Tuned at test time only.** The networks were trained with the 0.60 floor. Retraining all 20 networks
  does not fit before the 2 Dec code freeze. Both methods are treated the same way.
- **Old results stay.** The untuned Stage 2 results are kept and reported. The tuned ones are added, not
  substituted.

## 6. Additions fixed 27 Nov 2026, before the sweep results are opened

**The 75% is confirmed** (Rishit, 27 Nov). Section 3 is applied unchanged.

**Why the additions.** A validation diagnostic on 27 Nov (one seed, one network, nothing from the sweep or the
test seeds) showed that our urgent gate lets far fewer attackers through than Beta's (about 9% against 30%),
but also fewer honest helpers (35% against 44%). So the two methods sit at different points of the same
trade-off, and comparing them at their own settings mixes the quality of the trust estimate with how strict
the gate is. These additions compare them at the same cost. They change nothing in sections 3 and 4.

### 6.1 Same-cost comparison on validation (descriptive, from the sweep)

1. **Frontier.** For each method, its 10 configurations as points (urgent failed, urgent to attackers), mean
   over the 5 networks. The frontier is the set of points no other point of that method beats on both.
2. **Matched cost.** At each method's chosen urgent-failed level F, the other method's exposure is read off
   its frontier by linear interpolation between the two frontier points either side of F. Outside the
   frontier's range: not reported (no extrapolation).
3. **Reported:** ours' exposure minus Beta's at each matched level.
4. **Gate filtering**, per configuration and method: share of attackers passing the urgent gate, share of
   honest helpers passing, both from the logged refusal reasons. Shown as a figure: honest pass (x) against
   attacker pass (y).
5. **Validation is descriptive.** 5 networks, no claim from it. The claim comes from 6.2.

### 6.2 Test rerun (section 4, row 1): the comparison at the frozen settings

Unit, pairing and seeds as in Stage 2: one network averaged over the 5 test seeds; ours against Beta inside our
scheduler paired by training seed (10 pairs); t-intervals; Holm across the 7 attackers at familywise 0.05.

Per attacker:
- **Ours better:** urgent to attackers significantly lower after Holm, **and** urgent failed not higher by
  more than 0.5 points (upper end of its 95% interval below +0.5).
- **Ours worse:** urgent to attackers significantly higher after Holm, **or** urgent failed significantly
  higher by more than 0.5 points (lower end of its 95% interval above +0.5).
- **Otherwise:** no difference shown.

The 0.5-point margin is a judgement call, fixed now: about a third of the Stage 2 urgent-miss gap (2.84 against
1.34).

**Overall:** reported as counts out of 7 (better / no difference / worse). No single pass or fail; this
describes the cost of our trust in the honest world, and A3 is the central test.

### 6.3 One extra logged measure in every rerun

`attacker_below`: the time-averaged share of attacker helpers present that the urgent gate refuses, sampled
the same way as `honest_below`. It only records; the simulation is unchanged (checked against a stored row).
