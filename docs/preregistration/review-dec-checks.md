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

## Runs of 3 Dec 2026 (compute cap 6 h): design and decision rules, fixed before any of these runs

Test-only on the saved Stage 2 networks and the frozen tuned gates. Ours runs with R2 (the final design)
unless stated. Phase `rule20` -> results/rule20_runs.jsonl; phase `dec3` -> results/review_runs.jsonl.
Report: `python -m experiments.tuned_report dec3`. Arm suffixes: `_r2` (R2 on), `_ops<n>` (n operators),
`_skew<ms>` (clock offsets); each arm differs from its base arm only there (checked for every cell; every
existing cell builds the same config as before).

**1. Threshold rule on 20 seeds (`rule20`).** The best rule and plain Beta in the six A3 cells, on 15
fresh test seeds (88001 ... 88237, never used by any step), added to the 5 stored ones. Rule as in (i):
the rule holds up in a setting if its damage has a 95% interval over the 20 seeds that includes or lies
below 0. Also reported: rule minus plain Beta, paired by seed. The 20-seed result replaces the 5-seed one in
the paper.

**2. Ours + R2 with honest requesters (`dec3`, default setting, 7 attackers, 10 networks x 5 seeds).**
(a) Against Beta in our scheduler (stored tuned rows): the tuned default rule unchanged (Holm over the 7
attackers on exposure; better = significantly lower exposure with the failed-jobs interval below +0.5
points; worse = significantly higher exposure or failed-jobs interval above +0.5). (b) R2's cost: ours + R2
minus ours (stored tuned rows), paired by network, exposure and urgent failed per attacker, reported.

**3. Two operators instead of six (`dec3`, framing world).** With 2 operators the sponsor op00 owns the
RSUs of zones 1 and 3 (2 of 3), and half the cars: a stress test of R2. Ours + R2: control `none_ops2_r2`
and the lying-RSU arm `frame_rsu_ops2_r2`; Beta in our scheduler: `none_ops2` and `frame_ops2` (Beta does
not use the helper's claim, so its lying-RSU world is its framing world). Damage = honest refused, arm minus
control, paired by network. **Ours + R2 holds with two operators** if its damage interval includes or lies
below 0 and it is significantly lower than Beta's (paired by training seed). Otherwise the paper states the
limit. Also reported: exposure, receipts excluded by R2.

**4. Clock skew (`dec3`, bad-mouthing control world, ours + R2).** Every car and helper signs times with a
fixed clock offset in [-10, +10] ms (so two clocks can differ by up to 20 ms, against the 10 ms dispute
tolerance). Compared with the stored `none_r2` arm, paired by network: honest refused, exposure, urgent
failed. **Robust to +-10 ms skew** if all three difference intervals lie within +-0.5 points; otherwise the
sensitivity is reported and the paper states the clock synchronisation the design needs.

Run order: rule20, then dec3 (2, 3, 4). About 180 rule runs (minutes) and 600 learned runs (about 5 h).

## Runs of 4 Dec 2026: design, decision rules and predictions, fixed before any of these runs

Test-only on the saved Stage 2 networks and the frozen tuned gates; ours runs with R2. Phase `dec4` ->
results/review_runs.jsonl; report `python -m experiments.tuned_report dec4`. No new simulator code: the
cells use the existing arm suffixes `_r2`, `_ops<n>`, `_skew<ms>`. Checked before any run
(scratch config check): every dec4 cell builds a config that differs from its base arm only in the fields
its suffixes name. Queued in this order, so the run can be stopped early with the most important cells done:
1. clock offsets, 2. three and four operators, 3. deletion under R2, 4. ablated models, 5. ten operators.
Size: 1,430 runs (about 7 h on this PC); without item 5, 1,230 runs.

The predictions below come from Propositions 5 and 6 of the paper (Security Analysis), written before
these runs. A failed prediction is reported as failed; the rule, not the prediction, decides the verdict.

**1. Clock offsets (bad-mouthing control world).** Arms `none_skew<a>_r2` for a = 2, 4, 5, 6, 8 ms (0 and
10 are stored: `none_r2`, `none_skew10_r2`). Compared with `none_r2`, paired by network: honest refused,
exposure, urgent failed. **Robust at a** if all three difference intervals lie within +-0.5 points (the
3 Dec rule unchanged). Reported: the largest a such that every offset up to a is robust, and honest helpers
flagged by the detector per run. *Prediction (Proposition 6):* in the simulator an honest helper's
completion claim carries its delivery time, so with offsets of at most a per device an honest delivery is
disputed only if two offsets differ by more than the 10 ms tolerance, impossible for a <= 5 ms. Predicted:
no honest helper flagged and robust at 2, 4 and 5 ms. (Offsets also shift the car's signed time and so the
timeliness signal by up to a; that is why the rule, not the prediction, decides.)

**2. Operator count (framing world, sponsor's RSU lies).** n = 3, 4 (and 10, item 5). With n operators
the sponsor op00 owns the RSU of zone 1 only (RSU k belongs to operator k mod n) and 1/n of the cars:
33.3%, 25%, 10%. Ours + R2: `none_ops<n>_r2`, `frame_rsu_ops<n>_r2`; Beta in our scheduler: `none_ops<n>`,
`frame_ops<n>`. **Holds at n** if ours + R2's damage (honest refused) has an interval that includes or
lies below 0 and is significantly lower than Beta's, paired by training seed (the two-operator rule
unchanged). Reported: honest helpers flagged per run, receipts framed and excluded by R2. *Prediction
(Proposition 5):* framing alone can bar an honest helper only if the framing cars are not set aside as
withholding (their dispute coverage at most 50%) and they are more than 35% of the distinct cars the
helper served. With cars spread evenly, a framing car disputes with about (n-1)/n of its counterparties
and the sponsor's cars are about 1/n of a helper's, so both hold only near n = 2. Predicted: holds at
n = 3, 4 and 10.

**3. Deletion under R2.** B1 rerun with R2: `tamper / central_r2, ledger_r2` (careful attackers), against
the stored R2 collusion control `colluding / none_r2`. Rule as B1: the ledger protects if its damage on
urgent jobs sent to attackers is significantly lower than the central database's (paired by network); the
damage it leaves is reported as measured.

**4. Ablated models with dishonest requesters, R2 on.** No-GNN and scalar trust (8 networks each) in the
three A3 settings: `badmouth / none_r2, badmouth_r2`; `framing / none_r2, frame_rsu_r2`;
`colluding / none_r2, strict_r2`. Damage = R2 arm minus R2 control on the same network. Per model:
**holds up** in a setting if its damage interval includes or lies below 0; **passes against Beta in our
scheduler** by the A3 rule (damage minus Beta's stored damage, paired by training seed over the 8 shared
networks, Holm over 3; at least 2 of 3 significantly lower, none higher). Also reported: model minus
ours + R2, paired by training seed. Fixed interpretation: if both models hold up in all three settings,
the paper states that the protection against lying requesters does not depend on the graph encoder or on
the four dimensions; otherwise it states where it does.

**5. Ten operators.** As item 2 with n = 10. Lowest priority; dropped if time runs out.

Not run, and the paper says so: retraining with R2 or at the tuned floor, attacker shares with R2, filter
tuning, a Beta + R2 check, fresh seeds.

**Fabric epoch batches (no simulator runs).** Separate from the 1,430 runs: real epoch payloads are
captured once from the in-memory bridge (`CAPTURE=... MOCK=1 node fabric/bridge/server.js` with
`experiments.fabric_eval`), then replayed on the three-organisation network as ApplyEpoch transactions
of 1, 25, 50, 90, 150 and 250 receipts (30 transactions each, one at a time, fresh run namespace per
size; `fabric/bench/epoch_bench.sh`). Reported per size: commit latency mean / p50 / p95, endorsement
latency, payload bytes, records per transaction, receipts per second at one transaction at a time.
The paper's commit claim is replaced by the measured value for 50 to 90 receipts.

**5 Dec 2026: the 4 Dec runs were cancelled before any ran.** No `dec4` cell and no Fabric epoch-batch
benchmark was run; the paper reports none of them. Propositions 5 and 6 stay in the paper as analysis,
with the operator counts and clock offsets they predict stated as untested.

## Runs of 7 Dec 2026 (supervisor review): design and decision rules, fixed before any of these runs

**Design change, adopted before any run with it: the relay check.** Every result returns through the
local RSU (A3). When that RSU relayed no result and the car did not sign, the helper's signed delivery
claim is false: the receipt counts as an undelivered job against the helper instead of becoming a
dispute. A car's denial of a result the RSU did relay stays a dispute. Simulator:
`disputes.relay_check` (arm suffix `_rc`); chaincode: `receiptStatus`, with the flag read from the chain's
stored config, never from the filer; parity tests run with it off and on (all pass). Motivated by the
supervisor's review (item 3), not by any result with it. **Final design = ours + R2 + relay check**
("final" below). Existing cells build identical configs (checked: a stored run reproduces 61/61 fields).

Adaptive attacks added (item 2): `careful20`, a careful attacker that drops 20% of its urgent jobs and
contests each, under the urgent detector's 25% dispute-rate threshold; `_fs50`, a framing sponsor that
frames only half of the rival helpers (chosen by a hash of the helper id), so each framing car disputes
with well under half of the parties it deals with and is not set aside as withholding.

Test-only on the saved Stage 2 networks and frozen tuned gates. Phases `dec7core`, `dec7more` ->
results/review_runs.jsonl (stored test seeds); `dec7fresh` -> results/fresh_runs.jsonl on five seeds never
used by any step (89003, 89017, 89021, 89051, 89057). Order: dec7core, dec7fresh, dec7more (4,310 runs,
about 21 h; dec7more is in priority order and may be stopped early). Not run: REVS / REVS-T (only the
abstracts are available, so a faithful reimplementation is not possible), operator-selective attackers.

**1. Adaptive helper (dec7core).** careful20, default setting, 10 networks x 5 seeds: ours + R2 (`-_r2`),
final (`-_r2_rc`), Beta in our scheduler (`-`). Paired by training seed, exposure and urgent failed.
*Ours + R2 is vulnerable* if its exposure is significantly higher than Beta's. *The relay check closes the
attack* if final's exposure is significantly lower than ours + R2's and not significantly higher than Beta's.

**2. Final with honest requesters (dec7core).** Default setting, 7 attackers. Against Beta in our scheduler
(stored tuned rows): the tuned default rule unchanged (Holm over 7 on exposure; better = significantly lower
exposure with the failed interval below +0.5 points; worse = significantly higher exposure or failed
interval above +0.5). The gap closes on an attacker if final is not worse there by this rule. Also reported:
final minus ours + R2 (stored dec3 rows) per attacker, unadjusted, and the averages over the 7 attackers.

**3. Final under dishonest requesters (dec7core).** The A3 rule unchanged: damage = arm minus control on the
same network; final minus Beta's stored damage, paired by training seed, Holm over 3; passes if at least 2
of 3 significantly lower and none higher. Framing is run with the lying RSU (`frame_rsu`). Also reported:
whether every damage interval lies within +-0.5 points (the margin, fixed here, for "no measurable damage").

**4. Confirmation on fresh seeds (dec7fresh).** Final and Beta, both on the fresh seeds: rule 2 and rule 3
unchanged, plus the +-0.5 margin. The paper's headline claims are stated from these runs if they agree with
dec7core; if they disagree, both are reported.

**5. Deletion with the final design (dec7more).** `tamper / central_r2_rc, ledger_r2_rc` against the final
collusion control `colluding / none_r2_rc` (rule 3's control). The B1 rule unchanged.

**6. Adaptive framing (dec7more).** Final `frame_rsu_fs50_r2_rc` against `none_r2_rc` (framing control),
Beta `frame_fs50` against its stored `none`. Holds if final's damage (honest refused) has an interval that
includes or lies below 0 and is significantly lower than Beta's. Prediction (Proposition 5): holds, since
the sponsor's cars are about 1/6 of a helper's, under the 35% coverage threshold.

**7. Operator count and clocks with the final design (dec7more).** n = 2, 3, 4 operators, framing world with
the lying RSU; Beta n = 3, 4 (n = 2 stored). The two-operator rule unchanged, per n. Prediction
(Proposition 5): does not hold at n = 2, holds at n = 3 and 4. Clock offsets +-10 ms, bad-mouthing control
world: the 3 Dec robustness rule unchanged (all three intervals within +-0.5 points); prediction: not robust
(the relay check does not touch delivered jobs).

**8. Ablations with the final design (dec7more).** No-GNN and scalar trust, default setting, 7 attackers,
8 networks: per attacker, final minus the ablation, paired by training seed, unadjusted, as in Stage 2.
Reported, not claimed.

**9. Attacker share and short stays with the final design (dec7more).** 10% and 40% attackers: the honest
claim rule against each stored comparator (Holm over the comparators; at least 5 of 7, 2 unseen). Short
stays (10 s), camouflaged and careful: final minus per-RSU final, paired, reported.
