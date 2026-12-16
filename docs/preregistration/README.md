# Analysis rules and when they were fixed

Each document below was committed in the development repository before the runs it governs. The copies
here are unchanged, so they still use the project's working name (VeriSched-VEC) and refer to the
supervisor's emails and to file paths in that repository.

| Document | Governs (paper section) | Fixed | Development commit |
|---|---|---|---|
| `step2-proposed-settings.md` | Stage 2 settings and what each one tests | 8 Oct 2026 | `9ca14f8` |
| `step2-analysis-plan.md` | Stage 2 analysis: units, intervals, Holm correction, claim rule (Honest World) | 4 Nov 2026 | `98535bd` |
| `tuning-plan.md` | Gate tuning on validation seeds, selection rule, the tuned rerun (Gate Tuning) | 26 Nov 2026 | `8cdd280` |
| `a3-dishonest-requesters.md` | Dishonest requesters: settings, control arms, damage, pass rule | 26 Nov 2026 | `c7881a0` |
| `a3-filtered-beta.md` | Beta with the quantile and credibility filters | 28 Nov 2026 | `1b74cfa` |
| `review-dec-checks.md`, sections (a)–(i) | Lying RSU and rule R2; honest-refused split; RSU-checked Beta; threshold rule | 1 Dec 2026 | `9358426` |
| `review-dec-checks.md`, section B1 | Deleting failure receipts: central database against ledger | 1 Dec 2026 | `f9ad13f` |
| `review-dec-checks.md`, section "R2 adopted" | Rerun of the dishonest-requester settings with R2 | 2 Dec 2026 | `2a34759` |
| `review-dec-checks.md`, section "Runs of 3 Dec" | Threshold rule on 20 seeds; ours + R2 with honest requesters; two operators; clock offsets | 3 Dec 2026 | `bf321fe` |
| `review-dec-checks.md`, section "Runs of 4 Dec" | Cancelled on 5 Dec before any of its runs; nothing reported | 4 Dec 2026 | -- |
| `review-dec-checks.md`, section "Runs of 7 Dec" | Relay check (final design); final design in every setting, on stored and five fresh test seeds | 7 Dec 2026 | SHA-256 of the rules and code recorded before the runs: `results/dec7_rules_hash.txt` |

The paper states where a decision followed a result: the gates were tuned after the Stage 2 test results
showed the designed gate refusing most honest helpers, and rule R2 was added after the lying-RSU test
broke the first design. The relay check was added after the supervisor's review of 7 Dec, before any run
that used it.
