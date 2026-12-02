# A3: dishonest requesters, design and pass rule

Status: **approved by ma'am (26 Nov 2026); pass rule fixed and committed before any A3 run.**
- First drafted 23 Nov.
- Revised 26 Nov after her reply:
  - section 2(a) corrected;
  - absolute urgent-failure rates added;
  - runs only on the frozen, tuned configurations.

**When it runs:** after the gate tuning is frozen and committed (`docs/tuning-plan.md`), on those frozen
configurations of ours and of Beta inside our scheduler, never on the untuned ones.

## 1. What is tested

Ma'am's three cases, each mapped to a setting that already exists in `experiments/step2_main.py`:

| Her case | Setting (existing code) | What the dishonest cars do | Attackers |
|---|---|---|---|
| Unfair low ratings | `badmouth` | 10% of cars, any operator: for jobs they did receive, they withhold the signature (60% of jobs) or sign it late (50%) | all 7 types, mixed |
| Unfair low ratings by an operator | `framing` | All cars of one operator (the attackers' sponsor) claim that rivals' helpers never delivered | all 7 types, mixed, one sponsor |
| Colluding high ratings + RSU co-signing for its own operator's helper | `colluding` | The sponsor's cars sign fake on-time successes when its attackers fail; the sponsor's RSUs co-sign them | careful |

How it runs:
- **Test-only.** It uses the saved Stage 2 networks: 10 of ours and 10 of Beta inside our scheduler (betanet). Each runs with its frozen, tuned gate configuration.
- **Seeds.** The Stage 2 test seeds (5) are reused. Nothing is retrained.
- **Control arm.** Each setting gets one: the same world with no dishonest cars. This is not a new attacker.
  - The control is needed because ours and betanet already differ in the default world: ours refuses more honest helpers at the urgent gate, and betanet does better on careful attackers.
  - The question is how much each one *gets worse* when cars lie.

| Setting | Arms | Runs |
|---|---|---|
| badmouth | none, badmouth × (ours, betanet) | 200 |
| framing | none, frame × (ours, betanet) | 200 |
| colluding | none × (ours, betanet); collude: ours as built, ours strict, betanet | 250 |
| **Total** | | **650 (about 6.5 h)** |

Co-signing variants in the colluding setting:
- **As built:** if the local RSU belongs to the helper's operator, a peer RSU elsewhere co-signs. A remote peer cannot see whether a result came back.
- **Strict:** only the local RSU of another operator co-signs. Otherwise the receipt is unsigned and only bad news counts. Strict is the design used everywhere in Stage 2.
- **Betanet** has no co-signing either way.

## 2. Modelling check

### (a) Fake high ratings from cars of *any* operator: not run (ma'am, 26 Nov); stated as an assumption

The setting is `colluding_fraction` in `verisched/config.py`: some cars of any operator sign an on-time
success for an attacker that failed them. It is not run. The paper states it as an explicit assumption in
the Threat Model, not only in Limitations (text below).

**Correction to the 23 Nov draft.** That draft said "nothing stops it, in either method". That was wrong for
ours. What fails, and for whom:

| Method | Local RSU of the helper's own operator | Local RSU of another operator |
|---|---|---|
| **Ours, strict co-signing (the design)** | The receipt cannot be co-signed, so it is unsigned. An unsigned success scores nothing: **stopped** (the simulator does this correctly). | That RSU relayed the job and saw no result come back, so it should refuse to co-sign: **stopped by the design**. The simulator does **not** apply this check here; it does so only in the sponsor's branch (`colluding_operator`). This is a gap in the simulator, not in the design. |
| **Ours, as built (remote peer co-signs)** | A peer RSU elsewhere co-signs, but it never saw the job: **not stopped**. This is a real weakness of "as built", and the reason strict is the design. | As in strict: stopped by the design, not by the simulator. |
| **Beta inside our scheduler** | Takes the car's rating as given: **not stopped**. No co-signing by design. | Not stopped, same reason. |

So, run as coded, this case would understate ours. The fix would be to apply the same honest-RSU check in
the generic path. Ma'am chose not to run it, so the simulator is left as it is.

**The assumption ours relies on.** Results travel back through the local RSU, which therefore sees whether a
result arrived. The simulator assumes this relay throughout; it has no direct car-to-car delivery. If a
result could reach the car directly, the RSU could not tell a fake success from a real one, and only spot
checks would catch it.

**Threat Model text (draft):**
> Requesters are honest except in three cases:
> - a share of selfish cars that withhold or delay their signature (bad-mouthing);
> - the cars of an operator that sponsors attackers, which frame rival helpers or sign fake successes for their own attackers.
>
> Cars of other operators do not sign fake successes for attackers.
>
> Every result is relayed by the local RSU. An RSU of an operator other than the helper's therefore co-signs a receipt only for a result it saw delivered.

### (b) Bug in Beta's favour in the `colluding` setting: fixed (commit 85f3d62, ma'am's OK 26 Nov)

- **The bug.** The honest-RSU block of a sponsor's fake success also ran for Beta, which does not co-sign.
- **The fix.** The block now applies only when `disputes.attestation != "off"`.
- **Check.** A rerun of every Stage 2 cell (150 runs) is identical to the stored rows (`experiments/check_beta_fix.py`).
- **Colluding run after the fix** (first network, first seed):

  | Method | Fakes blocked | Fakes passed |
  |---|---|---|
  | Betanet | 0 | 36 |
  | Ours strict | 30 | 0 (2 unsigned) |
  | Ours as built | 27 | 13 |

## 3. Measures

Every measure already exists in the Stage 2 output rows, so nothing new is logged.

Primary measure, one per setting (used by the pass rule):

| Setting | Primary measure | Why |
|---|---|---|
| badmouth | honest helpers refused by the urgent gate (`honest_below`) | unfair low ratings attack honest helpers' trust |
| framing | honest helpers refused by the urgent gate (`honest_below`) | same |
| colluding | urgent jobs sent to attackers (`steady_sc_exposure`) | fake high ratings keep attackers trusted |

**Reported for every arm, as absolute rates and as the change against the control** (ma'am, 26 Nov):
- **urgent failed** (missed + wrong, % of urgent jobs);
- urgent missed;
- urgent jobs sent to attackers;
- honest helpers refused at the urgent gate;
- honest helpers barred.

These are reported, not used for the pass rule.

The table for each setting gives, per method:
- the absolute value without dishonest cars;
- the absolute value with them;
- the difference (mean over networks, with its 95% interval).

## 4. Pass rule (fixed before running)

1. **Unit:** one network, averaged over the 5 test seeds.
2. **Damage:** for each network, the primary measure with dishonest cars minus the same network's value in the control arm, on the same seeds.
   In the colluding setting, "ours" means ours strict (the design), and its control is strict co-signing with no
   fake successes. Ours as built enters only item 6.
3. **Test:** ours' damage minus betanet's damage, paired by training seed (10 pairs), t-interval. Holm across the 3 settings at familywise 0.05.
4. **A setting passes** if ours' damage is significantly lower after Holm.
5. **A3 overall passes** ("our trust is harder for dishonest requesters to manipulate") if at least 2 of the 3 settings pass and ours is significantly worse in none.
6. **Shown, not claimed:**
   - ours as built vs ours strict in the colluding setting (ma'am's RSU co-signing question), paired;
   - the level comparison (ours vs betanet with dishonest cars, no control subtracted);
   - the absolute urgent-failure rates of section 3.

## 5. Expected and honest caveats

- **Badmouth and framing should favour ours.** A co-signing RSU of another operator saw the delivery, so a car's false "never arrived" or "late" is disputed and doesn't count. Beta takes the car's rating as it is.
- **Colluding is the uncertain case.** Ours is protected only where the local RSU belongs to another operator. In zones where the RSU is the sponsor's own, the strict rule leaves the receipt unsigned, so the fake success scores nothing; this is the point of strict over as built.
- **New to both methods.** The networks were trained without dishonest cars (test-only, as ma'am asked), so both methods meet them for the first time.
- **Tuned gates.** Both gates are tuned on validation seeds without dishonest cars, so the tuning cannot favour either method in A3.
