# Checks asked for in ma'am's review of the paper draft (1 Dec 2026)

Status: **design and decision rules fixed 1 Dec 2026, before any of these runs.** All runs are test-only, on the
saved Stage 2 networks, the frozen tuned gates (`experiments/gate_frozen.json`) and the Stage 2 test seeds
(87011, 87013, 87037, 87041, 87049). Runner: `python -m experiments.tuned_run rev` (phase `rev`). Report:
`python -m experiments.tuned_report rev`.

Her priorities are (a) and (h). B1 (tampering, max one day) is designed separately once these are running.

## (c) Control arms: answered from the configuration, no run

The control arms are not shared. `setting_cfg` (experiments/step2_main.py):
- bad-mouthing control: attackers spread over all six operators (no sponsor);
- framing control (and framing): all attackers under one sponsor, op00 (`attacker_operators=1`).

Beta does not co-sign, so the attackers' operator does not change its runs, and its two controls are identical
(7.98% exposure). Ours does co-sign: where the local RSU is the sponsor's (zone 0), an attacker's receipts are
unsigned and only bad news counts, so ours does better in the framing world (7.65% against 8.93%). Each dishonest
arm is paired with its own control, so the damage numbers stand. The paper must say the controls differ.

## Correction found while designing (a)

The paper draft says a car's false "never arrived" is disputed because the co-signing RSU saw the delivery. In the
code it is disputed because **the helper's own signed completion claim** contradicts the car
(`Receipt.status`, verisched/records.py). The RSU's observation is used only in the collusion branch (an honest
RSU refuses to co-sign a fake success). The paper text is corrected to match the code.

## (a) Framing with the sponsor's RSUs lying

**Attack (`frame_rsu`).** As `frame`, and in addition: when the RSU filing a framed receipt is the sponsor's own
(zone 0, `rsu_operator == op00`), it files the receipt **without the helper's completion claim**, so the car's
"never arrived" stands undisputed. This is the only lie that RSU can add: it cannot forge the car's or the
helper's signature. Logged: `framed_rsu` (receipts falsified this way).

**Rule R2 (`disputes.cosigner_not_car_operator`).** The co-signer must differ from both the helper's operator and
the car's operator. A receipt whose local RSU belongs to the car's operator has no co-signer independent of the
requester, so it is not scored at all (neither good nor bad news). Logged: `excluded_car_operator`.
R2 is not a variant of the existing unsigned rule: "only bad news counts" assumes the filing RSU is the helper's
own, which has no reason to lie against it; here the filing RSU is the requester's.

**Cells (ours, 10 networks × 5 seeds each):**

| Cell | Purpose |
|---|---|
| framing / frame_rsu | does the lying RSU break ours? |
| framing / none + R2 | control under R2, and R2's cost against the stored framing control |
| framing / frame_rsu + R2 | does R2 repair it? |

Beta inside our scheduler needs no new runs: it does not co-sign, so its `frame_rsu` world is its `frame` world.

**Decision rule.**
1. Damage = honest refused (primary), arm minus control on the same network, as in A3.
2. **Breaks** if ours' damage under `frame_rsu` has a 95% interval entirely above 0.
3. Whether or not it breaks, ours' damage is compared with Beta's stored framing damage (paired by training seed,
   t-interval). This replaces the framing row of A3 in the paper, with the old row kept for reference.
4. **R2 repairs** if ours' damage under `frame_rsu` + R2 (against the R2 control) has an interval that includes or
   lies below 0, and is significantly lower than Beta's.
5. R2's cost is reported: R2 control minus stored control (honest refused, exposure, urgent failed).
6. If R2 is needed and adopted, the paper says so and bad-mouthing and collusion are rerun under R2 before
   submission (300 runs). If it is not adopted, the threat model states the limit and the title claims no more.

## (b) Honest refused, split by the local RSU's operator

New logged measures (recording only; the simulation is unchanged): `honest_below_same` and `honest_below_cross`,
the share of honest helpers refused by the urgent gate whose zone's RSU is / is not of the helper's own operator,
pooled over the same 10 s samples as `honest_below` (refused / seen, summed over samples).

**Cells:** bad-mouthing control (`badmouth / none`, all seven attackers mixed, attackers spread over operators)
for ours and for Beta inside our scheduler, 10 networks × 5 seeds each. The rerun must reproduce the stored rows
exactly on every existing field; any difference stops the analysis.

**Reported, not claimed:** both shares per method, mean over networks with 95% interval, and ours' same-minus-cross
difference (paired by network). Beta is the reference: it has no co-signing, so a same/cross gap there comes from
where helpers are, not from the unsigned rule.

## (h) Beta that ignores ratings the co-signing RSU contradicts

**Baseline (`rating_filter = "rsu"`).** Beta over the car's rating (1 if signed on time, else 0), with the strict
co-signing rule applied to ratings:
- if the local RSU belongs to another operator than the helper, it relayed the result and knows whether it was
  delivered by the deadline; a car rating that disagrees with that is dropped;
- if the local RSU is the helper's own operator (no independent co-signer), only a rating of 0 counts, as with
  ours' unsigned receipts.

No four dimensions (one Beta value fed to all four inputs, as Beta inside our scheduler), no spot checks, no
dispute detector. Logged: `ratings_filtered`.

It is run with two schedulers, so the scheduler is held fixed in each comparison:

| Method | Scheduler | Networks | Compared with |
|---|---|---|---|
| `betanet_rsu` | our GAT + MAPPO, Beta's saved networks and frozen gate | 10 | ours (paired by training seed); Beta inside our scheduler |
| `beta_rsu` | the plain-Beta threshold rule (margin 0.20, rank by claim) | none (rule) | plain Beta in the same settings (paired by seed) |

**Cells:** the six A3 cells (bad-mouthing, framing, collusion, each with its control) for each method:
`betanet_rsu` 300 runs, `beta_rsu` 30 runs, plus plain `beta` in the same six cells (30 runs) as its reference.

**Decision rule (betanet_rsu against ours).** Damage as in A3; ours minus `betanet_rsu`, paired by training seed,
Holm over the 3 settings.
- **The co-signing rule is the contribution** if no setting shows a significant difference.
- **The trust model adds to it** in each setting where ours' damage is significantly lower.
- If `betanet_rsu`'s damage is significantly lower than ours anywhere, that is reported as such.
Either outcome is reported. Also shown: `betanet_rsu` against Beta inside our scheduler (does the check remove
Beta's damage?), and the control-arm levels (what the check costs or gains when every car is honest).

## (i) The best threshold rule under dishonest requesters

`rule` (receipt trust, our co-signing, spot checks and detector; threshold rule, margin 0.05) in the six A3 cells:
30 runs. A rule has no networks, so the unit is the test seed (5).

**Decision rule.** The rule **holds up** in a setting if its damage has a 95% interval (over the 5 seeds) that
includes or lies below 0. Reported for each setting. If it holds up in all three, the paper says the learned
scheduler is one host among several for receipt trust, not a requirement.

## (4) First-contact exposure

Not computable from the stored rows: they hold per-run aggregates only, with no record of a helper's evidence at
the time it was chosen. Per ma'am's decision the sentence is dropped from the paper.

## B1: an operator deleting failure receipts, central database vs ledger (max one day)

Ma'am's framing: a central database lets the operator delete failure receipts; the ledger detects it.

**World.** The collusion control world: careful attackers, all under the sponsor op00, every car honest
(`colluding / none`, stored for ours). Ours only (receipt trust), 10 networks × 5 seeds per arm.

**What the sponsor does (`attack.tamper`).** It removes every *failure receipt* about one of its own helpers:
a receipt in which the car reports no on-time delivery (unsigned or signed after the deadline), including
disputed ones. Disputed receipts score no trust themselves but feed the urgent dispute detector, which is
what catches the careful attacker. (First drafted as "receipts that score trust"; corrected after a 2-minute
smoke run showed that definition misses the detector channel. No result had been computed.)

| Arm | Store | What happens to a failure receipt about a sponsor helper |
|---|---|---|
| `none` (stored) | ledger | nothing; the control |
| `central` | one database every operator can write | deleted, whoever filed it; nothing records that it existed |
| `ledger` | the Fabric design | filed by another operator's RSU: the deletion is refused, and any later edit of the off-chain store no longer matches the epoch's Merkle root on chain (counted as **detected**). Filed by the sponsor's own RSU (its own zone, unsigned): the sponsor can simply never file it, and **no ledger can detect a record that was never written** (counted as **omitted, undetected**) |

A deleted or omitted receipt never updates trust (deletion is modelled at write time).

**Measures, per arm:** urgent jobs sent to attackers, urgent harmed, urgent failed, honest refused; and per run
the receipts deleted (central), refused and detected (ledger) and omitted (ledger).

**Decision rule.** Damage = arm minus the stored control, paired by network, 95% t-interval.
- The ledger **protects** if its damage on urgent jobs to attackers is significantly lower than the central
  database's (paired by network).
- The residual damage the ledger leaves (from omission in the sponsor's own zone) is reported as it is, with
  its interval. If it is significantly above 0, the paper says the ledger protects records once written by
  another operator, not records an operator never writes.
- If B1 runs over one day, it moves to future work and the blockchain wording in the abstract and keywords is
  softened (ma'am, 1 Dec).

Runs: 2 arms × 10 networks × 5 seeds = 100 (phase `b1`).

## Run order and size

`rev` phase, about 640 runs: (a) 150, (b) 100, (h) 360, (i) 30. Heuristic cells take a few seconds each; the rest
about the same as A3 (roughly 6-7 h in all on this PC).

## R2 adopted (2 Dec 2026, after the (a) result): rerun of the A3 cells under R2

Result that triggered it (results/tuned_rev_report.txt): ours breaks under `frame_rsu` (+11.18, same as Beta) and
R2 repairs it (-0.08 [-0.13, -0.02]). R2 is adopted as part of the method. Fixed before any of these runs:

**Cells (ours, 10 networks x 5 seeds, phase `r2`, 250 runs):** `badmouth / none_r2, badmouth_r2`;
`framing / frame_r2` (cars lie only; its control `framing / none_r2` is already run); `colluding / none_r2, strict_r2`.
Beta inside our scheduler is not rerun: it does not use receipts, so R2 does not change it (its stored rows stand).
An arm ending in `_r2` is exactly that arm with `disputes.cosigner_not_car_operator` on (checked: every config
differs from its base arm only there; existing arms build the same configs as before).

**Decision rule: the A3 rule unchanged, with ours under R2.** Per setting, ours' damage = R2 arm minus R2 control
on the same network; ours minus Beta's stored damage, paired by training seed, Holm over 3. A setting passes if ours
is significantly lower; A3 passes under R2 if at least 2 of 3 pass and ours is significantly worse in none.
Also reported: R2's cost in each control (R2 control minus stored control: honest refused, urgent to attackers,
urgent failed), and the framing row with the lying RSU (`frame_rsu_r2`, already run).

Not rerun under R2, and the paper says so: the Stage 2 seven-attack comparison, the scale tests, the ablations and
B1. They describe the method without R2.
