# Co-Signed Receipts for Helper Trust in Vehicular Edge Computing

Code, trained networks, per-run results and analysis rules for the paper

> R. Kapur, H. Arora and A. Kaur, "Co-Signed Receipts for Helper Trust in Vehicular Edge Computing Under
> Dishonest Requesters," in preparation for submission to *IEEE Access*.

A car offloads an urgent job to a *helper*: another vehicle or a roadside edge server. In the paper, a
helper's trust is built only from execution receipts the helper cannot write itself. Each receipt compares
the completion time the helper promised with the time it delivered. It counts only when the car signs it
and a roadside unit (RSU) co-signs it, and that RSU's operator must be neither the helper's nor the
car's. The trust feeds a graph-attention MAPPO scheduler (one agent per RSU), and the receipts are kept
on Hyperledger Fabric. The experiments compare this with Beta reputation, filtered or not, when cars lie
about the service they received.

The final design adds two rules to the receipts: R2 (a receipt is not scored when the relaying RSU belongs to
the car's operator) and the relay check (a helper's delivery claim counts as a failure when the RSU relayed no
result). The project's final report (CS F376 Design Project, BITS Pilani, Dubai Campus) uses this final
design; its numbers come from `results/tuned_dec7_report.txt` and `results/final_report_numbers.txt`.

Everything here is test-only on saved networks, except for the training scripts. Every result in the
paper can be recomputed from the stored per-run files in a few minutes.

## Layout

| Path | Contents |
|---|---|
| `verisched/` | Simulator: churn, jobs, attackers, receipts, disputes, trust models, ledger, GAT + MAPPO policy |
| `experiments/` | Experiment drivers and analysis; the paper uses the files listed below |
| `fabric/chaincode/` | Ledger rules as Hyperledger Fabric chaincode (Node.js) |
| `fabric/bench/` | Fabric benchmark (`bench.js`) and the three-organisation script (`three_org.sh`) |
| `fabric/bridge/` | Bridge between the Python simulator and a Fabric network (end-to-end runs) |
| `data/` | The LuST corridor traces (07:30–08:30) used in all runs |
| `checkpoints/step2/` | Trained networks, `<method>_<training seed>.pt`. The paper's 66 are training seeds 124000–133000 (124000–131000 for `nognn` and `scalar`); `betanet` networks also serve the filtered and RSU-checked Beta variants |
| `results/` | Per-run results (`*.jsonl`, one row per run), the reports the paper's numbers come from, Fabric measurements |
| `docs/preregistration/` | Each experiment's analysis and decision rule, fixed before its runs |
| `tests/` | Unit tests, including parity between the chaincode and the simulator's ledger |

## Install

Python 3.12 (3.10 or later should work) and, for the Fabric parts only, Node.js 18 or later.

```
pip install -r requirements.txt
python -m pytest            # unit tests; the Fabric parity test needs node
```

SUMO is only needed to rebuild the traces in `data/` (`experiments/sumo_trace.py`).

## Recompute the paper's numbers from the stored runs

Each command reads `results/*.jsonl` and writes the report named next to it.

| Paper | Command | Report |
|---|---|---|
| Honest world, designed gate (Stage 2) | `python -m experiments.step2_report > results/step2_report.txt` | `step2_report.txt` |
| Honest world, tuned gate | `python -m experiments.tuned_merge` | `step2_tuned_report.txt` |
| Default setting, ours vs Beta in our scheduler | `python -m experiments.tuned_report default` | `tuned_default_report.txt` |
| Gate tuning (figure) | `python -m experiments.tune_gate --report` | `gate_tuning_report.txt` |
| Dishonest requesters (Table "Damage from dishonest requesters") | `python -m experiments.tuned_report a3 a3f` | `tuned_a3_report.txt`, `tuned_a3f_report.txt` |
| Lying RSU, honest-refused split, RSU-checked Beta, threshold rule | `python -m experiments.tuned_report rev` | `tuned_rev_report.txt` |
| Dishonest requesters with rule R2 | `python -m experiments.tuned_report r2` | `tuned_r2_report.txt` |
| Deleting failure receipts (central database vs ledger) | `python -m experiments.tuned_report b1` | `tuned_b1_report.txt` |
| Runs of 3 Dec: threshold rule on 20 seeds, ours + R2 with honest requesters, two operators, clock offsets | `python -m experiments.tuned_report dec3` | `tuned_dec3_report.txt` |
| Final design (R2 + relay check): honest and dishonest requesters, five fresh test seeds, deletion, operator count, clocks, ablations, attacker share, short stays, adaptive attackers | `python -m experiments.tuned_report dec7` | `tuned_dec7_report.txt` |
| Final report: final design against each comparator at 25% attackers, standard measures | `python -m experiments.final_report_numbers` | `final_report_numbers.txt` |
| Ledger timing on Fabric | measured; see below | `results/fabric/local-2org-500ms/`, `local-3org-500ms/` |

On Windows, set `PYTHONIOENCODING=utf-8` first.

## Rerun the experiments

A 300 s test run takes about 170 s on one CPU core; the drivers use ten worker processes and resume where
they stopped (finished jobs are skipped).

```
# test runs on the saved networks and the frozen gates (experiments/gate_frozen.json)
python -u -m experiments.tuned_run default a3 a3f att ablations rev b1 r2
python -u -m experiments.tuned_run --smoke r2          # a 2-minute run of every cell, not a result
python -u -m experiments.tuned_run rule20 dec3 dec7core dec7more dec7fresh   # runs of 3 and 7 Dec

# gate tuning on validation seeds, and the rule margins on the training window
python -u -m experiments.tune_gate
python -u -m experiments.tune_rule

# train and test every network from scratch (Stage 2; several days on a CPU)
python -u -m experiments.step2_main --stage 2
```

To rerun into an empty file, move the stored `results/*.jsonl` aside first; otherwise the stored jobs are
skipped. Seeds: training 124000–133000 (one per network), validation 141000–145000, test 87011, 87013,
87037, 87041 and 87049.

## Hyperledger Fabric

The benchmark runs on the Fabric v2.5 `test-network` from `fabric-samples`, with the orderer's
`BatchTimeout` set to 500 ms. `fabric/bench/three_org.sh` brings up three organisations (endorsement by
two of three), deploys `fabric/chaincode` and runs `fabric/bench/bench.js`; the header of each file gives
the steps. `tests/test_fabric_parity.py` checks that the chaincode and the simulator's ledger compute the
same trust to within 1e-12. `experiments/fabric_e2e.py` runs the scheduler against a live network through
`fabric/bridge`.

## Analysis rules

Each experiment's design and decision rule was written down and committed before its runs, in a
development repository whose history is not public. The documents are copied here unchanged; the
dates they were fixed are in [`docs/preregistration/README.md`](docs/preregistration/README.md). They
record the decisions as they were taken, including results that went against the method and the cases
where a rule was changed after a result (each one is stated in the paper).

## Data

The traffic comes from the Luxembourg SUMO Traffic (LuST) scenario: L. Codecá, R. Frank, S. Faye and
T. Engel, "Luxembourg SUMO Traffic (LuST) Scenario: Traffic Demand Evaluation," *IEEE Intelligent
Transportation Systems Magazine*, 2017. `data/` holds the corridor extracted from it, not the scenario
itself.
