# Step 2 analysis plan

Version 3, 11 November 2026, after your email of 11 November (email 8). Version 2 (7 November)
followed the sizing pilot; its changes are marked **(v2)**. Version 3's changes are in the next
section and marked **(v3)** where they touch older text.

## Version 3: what changed after email 8 (fixed before any Stage 2 result)

- **Fresh seeds.** The pilots chose the network count (10) and which claims we make (the claim
  against per-RSU trust dropped, C4 narrowed), so Stage 2 uses none of their seeds. Training seeds
  124000-133000 (the pilots used 121000-123000); test seeds 87011, 87013, 87037, 87041, 87049 (the
  pilots and Step 1 used 86011-86041). The rule's and Beta's margins were tuned on the training
  window (seeds 141000-145000), not on any pilot, so they stay. The 120 iterations came from the
  learning-curve pilot on its own networks; they stay, and the report says so. Pilot results are
  reported as pilots only, never pooled with Stage 2.
- **New method, run first: Beta in our network ("betanet").** Our GAT+MAPPO network and urgent
  gate, trained and tested with Beta reputation as its trust: every trust slot holds Beta's one
  on-time score, and none of our receipt checks run (no co-signing, no dispute detector, no spot
  checks). It differs from ours only in where trust comes from, so it tests our trust model with the
  scheduler held fixed. 10 networks on the same training seeds as ours. Order: ours and betanet are
  trained first in seed pairs (5 + 5, then 5 + 5), then tested in the default setting (7 attackers)
  with Beta, before anything else in Stage 2. 10% and 40% attackers follow with the rest.
- **Rule for betanet (same as C1).** Ours must be lower on urgent jobs sent to attackers with the
  Holm-corrected 95% interval excluding zero, for at least 5 of 7 attackers, including at least 2 of
  the 3 unseen. Holm now corrects across five comparators (no-trust, best rule, Beta, betanet,
  per-RSU trust). The network count stays 10; it is not re-sized from these results. Urgent jobs
  harmed and urgent misses are reported beside it.
- **Early warning.** If the betanet rule fails, or the mean gap is under 1 point on urgent jobs sent
  to attackers, the supervisor is told the same day, before the rest of Stage 2 is read.
- **By deadline class.** Every run now also records, for urgent, efficiency and best-effort jobs
  separately: jobs, missed, sent to an attacker, and sent to an attacker then missed or wrong.
- **Paired differences.** Learned vs learned is now reported per network, paired by training seed
  (both methods trained on the same episode seeds and tested on the same test seeds), as a mean
  paired difference with a 95% t-interval; the Welch interval is shown beside it. Learned vs rule was
  already paired. This includes the sharing settings.
- **The 91% check.** Beta ranked by reputation failed 91% of urgent jobs. Whether load piling onto
  the top-ranked helpers caused it is tested in experiments/check_beta_load.py, with its reading
  fixed before running. **Result:** overload, but not piling onto a few. Against Beta ranked by claim:
  the 3 most-used helpers take 13.8% vs 12.2% of urgent jobs (no real concentration; it uses more
  helpers, 522 vs 330), but the chosen helper already holds 2,403 vs 76 Mcycles of work, is past the
  deadline by the RSUs' own record 95% vs 19% of the time, and 98.6% of failed urgent jobs went to
  such a helper (90% dropped; only 19% went to an attacker). Ranking by reputation ignores the queue,
  so every class of job lands on backlogged helpers and the whole fleet saturates: on average only
  1.2 candidates could still meet an urgent deadline, against 13.6. By the fixed reading, "piling"
  is not supported as stated (concentration fails); the cause is overload from ignoring load.
- **Scope.** The combined shared + per-operator trust is future work, not built. The single-operator
  attacker stays in the paper as a stated limitation.

## What changed in the design

- **Co-signing:** the strict rule is now the default for every receipt-based method. Only an
  independent RSU on the spot co-signs. An unsigned receipt counts only if it reports a failure.
  The rule as built appears only in the colluding setting, to show the attack.
- **Pilot result (strict rule):** for our method it costs urgent misses +0.05 points and honest
  helpers refused +2.4 points, and it stops every fake. 10% of cars falsely reporting failures
  changes nothing. For the trust-threshold rule it costs more (urgent misses +1.0, refused +9 points;
  honest helpers barred 19% as built, 16% strict), and we will report that. The rule overloads
  honest helpers, and their real late deliveries count against them.
- **Rejoin attacker (v2):** with the mix-trained networks there is **no difference** between ours
  and no-trust (0.01% vs 0.02%, one or two jobs per run). Neither sends anything to this attacker,
  so it was not a real test. It is replaced by a stronger one: after each rejoin the attacker is
  honest in both its adverts and its work for 30 s, rebuilding trust under the new identity, then
  cheats again. In a 90 s smoke run it reached 8.2% of our urgent jobs (no-trust 2.6%), though most
  in its honest period: urgent jobs harmed stayed at about 0.1%.
- **Starting trust (v2):** 0.5 was a design choice, not tuned: an unknown helper is neither trusted
  nor condemned. It is a large sensitivity: at 0.3 our urgent misses rise to 21%. Stage 3 tests 0.3,
  0.4 and 0.6.
- **Deposits:** with one complicit operator and deposits on (the case Fabric's permissioned
  enrolment leaves), rejoins fall from 538 to 33 per run.
- **New outcome:** urgent jobs harmed, meaning sent to an attacker and then missed or returned
  wrong.
- **New baseline:** Beta reputation (Jøsang and Ismail) over cars' ratings of each job, run with the
  same threshold rule.
- **A different road at lighter load (v2):** road 31496, 1,976 m with 7 traffic lights and 5 RSU
  zones (corridor 1 has 3), the busiest straight two-way stretch of that length after corridor 1's
  road. Its traffic is LuST's own calibrated demand (the scenario's DUA routes, the same SUMO
  configuration as corridor 1), not randomTrips. 86 cars on the stretch on average: about 17 per
  zone against corridor 1's 32.
- **Best rule tuned (v2):** its margin above the trust floor (0.1) had been set by design, never
  tuned on LuST. It is now tuned on the 07:30–08:00 training window with seeds 141000–145000, none a
  test seed: margins 0 to 0.3, choosing the fewest urgent jobs that failed the car (misses plus
  wrong results). Beta is tuned the same way, separately.

## Common protocol

- **Traffic:** LuST, a calibrated SUMO scenario. Corridor 1 unless stated. Training on
  07:30–08:00, testing on the held-out 08:00–08:30.
- **Training:** 120 s episodes, 120 iterations, on a mix of four attackers (obvious, subtle,
  camouflaged, on-off). Every network is trained on the strict rule.
- **Testing:** 300 s runs and 5 test seeds (87011, 87013, 87037, 87041, 87049) **(v3)**. Steady state is
  after the first 60 s; the first minute is reported separately. Seven attackers, of which careful,
  delayed and manipulation are never seen in training.
- **Outcomes in every run:**
  - urgent jobs sent to attackers;
  - urgent jobs harmed;
  - urgent deadlines missed;
  - all jobs missed;
  - urgent p95 latency and car energy;
  - honest helpers barred, and refused by the urgent gate;
  - unsigned receipts;
  - ledger writes and bytes.

## Methods

| Method | What it is |
|---|---|
| **Ours** | GAT+MAPPO, four-dimensional trust, urgent gate, shared ledger |
| No-trust | same network, no trust anywhere |
| Per-RSU trust **(v2)** | the same network, **trained and tested** with each RSU keeping its own trust |
| No GNN, scalar trust | ablations: no graph network; one trust score instead of four |
| Best rule | trust threshold, then fastest claim; margin tuned on the training window. At default also run under the co-signing rule as built **(v2)** |
| Beta reputation | the same rule over Beta reputation (reputation baseline). It uses cars' ratings, not receipts, so the co-signing rule does not affect it |
| Beta in our network **(v3)** | our network and gate with Beta reputation as its trust, no receipt checks; 10 networks |
| MCT | minimum completion time, no trust (classical baseline) |

## Claims, and the settings that support them

| Claim | Settings |
|---|---|
| **C1** Ours sends fewer urgent jobs to attackers, and fewer are harmed, than no-trust, the best rule and Beta. Per-RSU trust is reported beside them, not claimed against **(v2, after the sizing pilot)** | default (stage 2); 10% and 40% attackers (stage 2); all seven mixed, corridor 2 (stage 3) |
| **C2** The cost: ours misses slightly more urgent deadlines than no-trust. Reported as found, not as a claim to win | same settings |
| **C3** Sharing: at the default 20 s stays, per-RSU trust comes close to ours (sizing pilot), so this is tested where it should matter, short stays and operator-selective attackers, and reported as found at default | default; short stays of 10 s (stage 2, moved up after email 7) |
| **C4** Cross-operator evidence catches an operator-selective attacker that per-operator trust misses. **(v3, after the sharing pilot)** narrowed: shown, not claimed; it holds only for the attacker that cheats 5 of 6 operators | selective: cheats all but its own operator; cheats one; cheats one, then moves (stage 2, moved up after email 7) |
| **C5** Independent co-signing stops colluding operators and fake own-car evidence; the fallback survives bad-mouthing | colluding (as built vs strict vs Beta); own cars (cap off vs on); bad-mouthing cars; **(v2)** framing: a colluding operator's cars claim non-delivery on every job a rival's helper does for them, signed by whichever RSU attests or unsigned (stage 3) |
| **C6** Each component helps: graph network, four dimensions | default only |
| **C7** Receipts only beat receipts plus self-reports | self-reports (stage 3) |
| **C8** Carried-in records shrink the first-minute cost | 50% returning helpers (stage 3) |
| Limitation | rejoin, honest 30 s, cheat again; with and without deposits (stage 3) |
| Sensitivity | 72 connected cars; no edge servers; starting trust 0.3 / 0.4 / 0.6 (stage 3) |

All the settings you asked for map onto a claim, so none is dropped. The load settings
are labelled sensitivity, not a claim.

## Statistics

- **Unit:** one network. Each network's result is its mean over the 5 test seeds. Intervals across
  networks therefore include the variation between training runs.
- **Learned vs learned** (ours vs no-trust, per-RSU trust, ablations): difference of means with a
  95% Welch interval across networks. Every learned method has its own networks **(v2)**, so the
  comparisons are unpaired.
- **Learned vs rule** (rules have no training seed): per network, ours minus the rule on the same 5
  test seeds, with a 95% t-interval across networks. Intervals paired by test seed are reported
  alongside.
- **Family correction:** for the main claim, Holm correction across the four comparators.
- **Reporting:** absolute differences with relative reductions, and every setting is reported,
  including those where ours does not win.

## Main-figure rule (fixed before running)

The main figure is the default setting: urgent jobs sent to attackers, and urgent jobs harmed, for
every method and attacker, with urgent misses beside them.

Claim C1 holds if ours is lower than **each** of no-trust, the best rule and Beta on
urgent jobs sent to attackers, with the Holm-corrected 95% interval excluding zero, for at least 5
of the 7 attackers, including at least 2 of the 3 unseen ones. Otherwise the figure shows what was
found and the claim is narrowed to the attackers where it holds. The deadline cost against no-trust
(C2) is reported in the same figure whatever it is. Per-RSU trust is shown in the figure with its
interval against ours, and Holm still corrects across all four comparisons **(v2)**.

## Number of networks (v2: from the sizing pilot)

Version 1 sized Stage 2 from the pooled gap against no-trust, our easiest comparison. A sizing
pilot, with its rule fixed before running, now gives the gap per attacker for every comparator:
3 networks each of ours, no-trust and per-RSU trust (full Stage 2 recipe, Stage 2's first three
training seeds), tested on all 7 attackers in the default setting against the tuned rule, the rule
as built, and Beta. For each attacker, the networks per method for 80% power at the Holm worst case
(two-sided α = 0.05/4); against each comparator the claim needs 5 of 7 attackers with 2 of the 3
unseen; Stage 2 uses the largest count, at least 10; above 20, the claim against that comparator
is narrowed instead.

Urgent jobs sent to attackers, steady state (%):

| Attacker | Ours | No-trust | Per-RSU | Rule (tuned) | Rule (as built) | Beta |
|---|---|---|---|---|---|---|
| obvious | 0.00 | 0.02 | 0.01 | 0.12 | 0.15 | 6.24 |
| subtle | 0.84 | 1.94 | 0.88 | 6.81 | 7.87 | 29.27 |
| camouflaged | 2.80 | 7.11 | 3.68 | 4.40 | 4.96 | 8.96 |
| on-off | 4.58 | 12.88 | 5.31 | 12.26 | 13.59 | 25.73 |
| careful (unseen) | 4.25 | 6.83 | 5.02 | 7.08 | 7.95 | 13.82 |
| delayed (unseen) | 2.89 | 20.25 | 3.17 | 7.49 | 8.86 | 11.29 |
| manipulation (unseen) | 17.03 | 21.08 | 17.33 | 20.25 | 21.87 | 21.26 |

Networks needed for the claim: no-trust 10, rule 2, Beta 2, **per-RSU trust 95**. Against per-RSU
trust the gaps are 0.01 to 0.88 points; only camouflaged (4) and careful (8) would be reachable.

So, by the rule: **Stage 2 uses 10 networks** each for ours, no-trust and per-RSU trust, and the
main claim against per-RSU trust is dropped (C1 and C3 above). The pilot's 9 networks are Stage 2's
first three of each, so the pilot data enters the final analysis.

Three more things the pilot shows, reported as they are:

- **Deadline cost (C2):** ours misses more urgent deadlines than no-trust for 4 attackers (by 0.6
  to 1.4 points) and fewer for 3 (most for delayed, by 9.9 points).
- **Manipulation:** every method sends about 17 to 22% of urgent jobs to this attacker; ours helps
  least here.
- **Rule as built vs strict:** the rule sends 0.03 to 1.6 points more to attackers under the
  co-signing rule as built, so our gap over the rule does not come from the stricter receipts.

## Sharing pilot (11 Nov)

Same rule, fixed before running (experiments/pilot_sharing.py). Per-operator trust trained as its
own method (3 networks, Stage 2's first three seeds); ours, no-trust and per-RSU trust reuse the
sizing pilot's networks. Held-out window, 5 test seeds each.

Helpers stay 10 s: urgent jobs sent to attackers, steady state (%).

| Attacker | Ours | Per-RSU trust | No-trust | Gap to per-RSU | Networks needed |
|---|---|---|---|---|---|
| camouflaged | 3.79 | 4.99 | 9.59 | +1.20 | 8 |
| careful | 5.85 | 7.21 | 9.15 | +1.36 | 7 |

Operator-selective attackers: urgent jobs sent to an attacker that cheats that car's operator (%).

| Attacker | Ours (shared) | Per-operator trust | No-trust | Rule, shared | Rule, per-operator | Gap | Networks needed |
|---|---|---|---|---|---|---|---|
| cheats 5 of 6 operators | 4.36 | 8.12 | 6.63 | 6.63 | 12.64 | +3.76 | 2 |
| cheats 1 operator | 2.96 | 1.59 | 3.31 | 3.38 | 2.64 | -1.37 | never |
| cheats 1, moves at 150 s | 3.14 | 1.71 | 3.46 | 3.67 | 2.99 | -1.44 | never |

By the rule: **C3 holds within reach (8 networks)**; with 10 s stays the per-RSU gap is about 1.3
points, against 0.01 to 0.88 at 20 s. **C4 needs 2 of 3 attackers and gets 1, so it is narrowed:
shown, not claimed.** These settings use 10 networks per method, as already planned.

What it means: shared trust pools evidence, so it wins when the attacker cheats most operators. When
it cheats only one, its honest work for the other five keeps its shared score high, and
per-operator trust, which only sees the victim operator's evidence, does better. Ours is barely
ahead of no-trust there (2.96 vs 3.31). A scheduler that sees both shared and per-operator trust
could get both, but that idea comes from this data, so it would be a new method tested on fresh
seeds, only if the supervisor agrees.

Stage 3 uses 5 networks for now; that is revisited once Stage 2 gives real spreads, especially for
C3 and C7.

## Runs

| Stage | What | Size | Time on this machine |
|---|---|---|---|
| 1 | smoke test of every setting | 278 combinations, one short run each | done: 31 min, 0 failed |
| 2 | training **(v3)** | 66 networks × 120 iterations, all on fresh seeds; ours and betanet first | about 49 h, about 59 h with cooling pauses |
| 2 | all Stage 2 settings **(v3)** | 5,820 test runs | about 29 h, about 35 h with cooling pauses |
| 3 | training (self-report networks) | 5 networks × 120 iterations | about 7 h |
| 3 | the other 14 settings | 2,900 test runs | about 14 h |

Stage 2 takes about 4 days **(v3)**; ours vs betanet in the default setting is ready after about
21 h. Stage 3 starts only after you have looked at stage 2.

## Blockchain overhead

Every run records ledger writes and bytes stored. Trust-query latency and ledger cost on a real
Fabric network belong to the Step 3 blockchain table.

## Compute

- **Machine:** Intel Core i5-12400F (6 cores, 12 threads), 32 GB RAM, NVIDIA GeForce RTX 5070
  graphics card (12 GB). 10 runs in parallel.
- **One 300 s test run:** 168 s on one core: simulation 61%, network decisions 34%, features 5%.
  Tests are CPU-bound, and the graphics card does not help them: each decision is a single small
  network call.
- **One training iteration:** 126 s on the CPU alone: episode 60%, PPO update 40% (50 s). With the
  update on the graphics card it took 90 s (update 8.5 s). A check of 3 seeds × 25 iterations each
  way was **inconclusive (v2)**: the spread between seeds is larger than the 0.5 points it tested,
  so it can show neither that the two learn the same nor that they differ. Training stays on the
  CPU for consistency with the pilots, about 210 s per iteration with 10 networks side by side.
- **What would help further:** more CPU cores, or a cluster, would speed up both test runs and
  training episodes almost linearly.
