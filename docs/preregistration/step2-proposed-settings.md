# Step 2: proposed settings, for approval before any run

Draft, 8 Oct 2026. The supervisor asked that the list of settings be fixed before running and that
every setting be reported, including those where the proposed system does not win. This is that list.
Items marked **decision** need the supervisor's choice.

## Common protocol (all settings)

- **Traffic:** LuST (a calibrated SUMO scenario), corridor 1 (1,219 m, 3 RSU zones). Training on
  07:30-08:00, testing on held-out 08:00-08:30.
- **Runs:** 300 s, first minute and steady state reported separately, 5 test seeds (86011, 86017,
  86027, 86029, 86041), new default defences (0.5 s blocks, urgent dispute detector, 2 verifiers).
- **Training (items 4, 5):** episodes of **120 s** (was 45 s), 60 PPO iterations; **5 training seeds
  per learned variant**, 10 for the two variants in the main comparison (proposed, no trust) -
  **decision:** 5 everywhere, or 10 for the main pair.
- **Statistics (item 4):** each learned variant is summarised per training seed (mean over the 5 test
  seeds); differences against the rule, and between variants, get a 95% interval **across training
  seeds**, so the interval includes the variation between training runs. Test-seed intervals are
  reported alongside.
- **Outcomes reported everywhere (items 10, 15):** urgent jobs to attackers; urgent deadlines missed;
  all jobs missed; urgent p95 latency; car energy; and, for honest helpers, the share permanently barred
  (any violation), the share below the 0.60 urgent threshold (time-averaged over steady state), and the
  share flagged by the urgent dispute detector. Absolute differences with relative reductions.

## Attackers (item 3)

Seven types, each 25% of helpers in the default setting:

| Type | Behaviour | Status in code |
|---|---|---|
| Obvious liar | claims an empty queue, near-best hardware; drops half its urgent jobs | done |
| Subtle liar | understates its queue by 30%, mild hardware exaggeration; drops half its urgent jobs | done |
| Camouflaged liar | true hardware, claims to be idle; drops half its urgent jobs | done |
| Careful attacker | no lies; drops half the urgent jobs it is given | done |
| **On-off** | alternates honest and attacking phases (20 s cycle) | built; not in the final evaluation |
| **Delayed execution** | delivers urgent jobs late (service time × factor) | built; not in the final evaluation |
| **Result manipulation** | returns plausible wrong results on a share of urgent jobs; caught only by spot checks | built; not in the final evaluation |

## Training regime (item 7) - **decision**

- **Option A (recommended):** train each learned variant once against a **mix** of four attacker types
  (obvious, subtle, camouflaged, on-off) and test it against all seven plus the mixed setting. The
  operator never knows which attacker it faces, so one network for all is the realistic case. Three
  types (careful, delayed execution, result manipulation) are then **never seen in training**, which
  answers item 7 directly.
- **Option B:** one network per attacker type, as now, cross-evaluated against every other type: a
  7 × 7 matrix. About 2-3 times the compute of option A.

## Settings

| # | Setting | What changes | Schedulers | Retrained? |
|---|---|---|---|---|
| S1 | Default | as above, all 7 attackers | all 11 rows of the brief's baselines, plus the 3 heuristics without trust | yes (main training) |
| S2 | Attacker share 10% | `attacker_fraction` 0.10 | best rule, proposed, no trust, MCT without trust | no (S1 networks) |
| S3 | Attacker share 40% | `attacker_fraction` 0.40 | same | no; retrain only if the proposed system loses clearly - **decision** |
| S4 | More cars | connected share 0.375 → 0.75 (about 36 → 72 cars) | same | no |
| S5 | Fewer edge servers | 2 → 0 edge servers per zone | same | no |
| S6 | Mixed attackers | all 7 types in the same run, equal shares of the 25% | same | no |
| S7 | Second traffic setting (item 8) | **decision:** a second LuST corridor at the morning peak, or corridor 1 at the evening peak (17:00-18:00) | same | evaluated twice: S1 networks as-is (transfer), and networks retrained on the new setting's training window |
| S8 | Carry-over trust (item 9) | helpers that return keep their ledger record from a previous 300 s session; returning share 0%, 50%, 100% | best rule, proposed | no |

Every combination of setting × attacker × scheduler above is run and reported.

## New code needed before running

1. Mixed attacker types in one run (S6): attackers currently share one profile.
2. Carry-over of ledger records between sessions (S8).
3. Honest-node outcome counters (item 10): currently only "honest flagged" is recorded.
4. Per-training-seed statistics in the reports (item 4).
5. Training on the GPU (RTX 5070), to make 120 s episodes and 5-10 seeds affordable.

Each change gets a test, and the existing 149 tests must still pass.

## Compute estimate (CPU only, before any GPU speed-up)

- Training: about 2 h per network at 120 s episodes. Option A: 7 learned variants × 5 seeds = 35
  networks, +10 for the main pair at 10 seeds, +15 for S7 retraining: about 120 CPU-hours, about 12 h
  on 10 cores.
- Evaluation: about 2.5 min per learned 300 s run. S1-S8 with option A come to roughly 5,000 learned
  runs: about 200 CPU-hours, about 20 h on 10 cores.
- In total about 1.5 days of continuous running on this machine; option B adds about a day. GPU
  training may cut the training share substantially; to be measured.

## Not in Step 2 (Step 3)

Fabric with six organisations on a machine that keeps real-time pace, the blockchain metrics table and
the central-database comparison depend on hardware: **decision** between paid GitHub runners, a cloud
VM, or a Linux machine.
