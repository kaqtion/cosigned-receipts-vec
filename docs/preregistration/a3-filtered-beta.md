# A3 against filtered Beta: design and pass rule

Status: **fixed 28 Nov 2026, before any filtered-Beta test run.** Asked for by Rishit after the A3 result
(`results/tuned_a3_report.txt`: ours passes 3/3 against plain Beta inside our scheduler). Ma'am to be told;
she listed filtered Beta as optional on 26 Nov.

## Why

A3 compares ours with Beta that accepts every car's rating. A reviewer will ask whether a Beta that filters
unfair ratings would do as well. Round 4 of the literature check (`docs/novelty-options.md`) already said the
robustness claim is fair only against a defended rating baseline.

## The two baselines

Both are Beta inside our scheduler (`betanet`) with one change: a filter on cars' ratings, added at test
time. Everything else is unchanged:
- its 10 saved networks;
- its frozen gate (urgent floor 0.50, `experiments/gate_frozen.json`);
- its forgetting rate;
- no co-signing, no spot checks, no dispute detector.

The configurations differ from betanet's only in `rating_filter`, checked in code for every cell.

| Name | Filter | Source | Parameter |
|---|---|---|---|
| `betanet_wj` | Quantile filter. A car's rating counts only if the helper's current reputation lies between the q and 1-q quantiles of that car's own Beta opinion of the helper (all its ratings of it, with the same forgetting) | Whitby, Jøsang and Indulska, the filtering companion of the Beta reputation system we use | q = 0.01, the value usually used with it; not tuned |
| `betanet_cred` | Rater credibility. Each car keeps a Beta count of how often its rating agrees with the reputation of helpers that have at least 5 units of evidence (`evidence_weight_k`). A car below 0.5 credibility is ignored | The standard consensus-based rater-credibility idea | floor 0.5, the neutral point; k = 5 reused; not tuned |

Applied as each rating arrives (online), against the reputation the relaying RSU currently sees. The original
quantile filter recomputes the whole set of raters in rounds. The online form is stated as a deviation.

**Known limit, stated before the run.** With helpers staying about 20 s, a car rates a given helper only a
few times. The quantile filter can only reject a car whose opinion is sharp, so it may filter little. That is
why the credibility filter, which judges a car across all the helpers it rates, is run too.

**Not tuned, on purpose.** Both filters keep fixed parameters and betanet's frozen gate. Tuning them would need
a validation sweep, which was not done for this addition. This is stated in the paper.

## Runs

Test-only, Stage 2 test seeds (87011, 87013, 87037, 87041, 87049), 10 networks per baseline, once:

| Setting | Arms | Attackers |
|---|---|---|
| badmouth | none, badmouth | all 7, mixed |
| framing | none, frame | all 7, mixed |
| colluding | none, strict | careful |

That is 6 cells × 2 baselines × 10 networks × 5 seeds = **600 runs** (`python -m experiments.tuned_run a3f`).
Ours' rows are the A3 rows already stored. Every run also records `ratings_filtered`, the number of ratings
the filter dropped.

## Pass rule

The same as A3 (`docs/a3-dishonest-requesters.md` section 4), with each filtered baseline in Beta's place:
- **Damage** = dishonest arm minus the same network's control arm.
- **Primary measure:**
  - badmouth and framing: honest helpers refused;
  - colluding: urgent jobs sent to attackers.
- **Test:** ours minus baseline, paired by training seed, 95% t-interval.
- **Holm:** over all 6 tests (3 settings × 2 baselines).

**Verdicts:**
- Per baseline, ours **passes** if its damage is significantly lower in at least 2 of 3 settings and
  significantly higher in none.
- **"Ours is more robust than filtered Beta"** is claimed only if ours passes against both baselines.
- If ours passes against one baseline only, the result is reported exactly that way.

**Shown, not claimed:**
- absolute values per arm;
- filtered Beta minus plain Beta, i.e. how much each filter helps Beta;
- the control arms against plain Beta's, i.e. whether a filter costs Beta anything when every car is honest;
- `ratings_filtered`.
