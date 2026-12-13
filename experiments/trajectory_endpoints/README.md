# Reference-assisted endpoint study

Run from the experiment branch with the local frozen inputs. Use a different directory for every new run.

```sh
python -m experiments.trajectory_endpoints.study ARTIFACTS exports/vct_2026/catalog.jsonl RUN/checked
python -m experiments.trajectory_endpoints.external ARTIFACTS exports/vct_2026/catalog.jsonl RUN/validation
python -m experiments.trajectory_endpoints.review RUN/checked RUN/validation RUN/queue
python -m pytest -q experiments/trajectory_endpoints experiments/trajectory_attribution
```

Required local inputs are the historical score ledger under `trajectory-gap-blind-20261212`, the detector archive under `trajectory-long-gap-a-native-20261211`, and the frozen validation windows, routes and corrected checkpoints under `trajectory-evidence-v3` and `trajectory-gap-blind-20261212`. The last command that generates data produces a CSV with one row per original severe support group. Blank counts denote unavailable comparisons. The CSV includes only points already severe at baseline. The full paired reports include newly introduced severe errors.

The study keeps observation times fixed. A maximum-cardinality assignment with minimum total distance matches available interpolated RIB references to retained detections. The straight control uses the same simple interpolation as the interventions. Identity reselects the matched detection for a player. Center moves the original detection to its spatially inferred owner's reference. Joint moves a matched player's detection to that player's reference. These three arms retain original endpoints when the relevant match is missing. Perfect always injects reference endpoints. Replacing one target's support does not simulate reassignment of the full roster. References are used in both intervention and evaluation. Never use this output for training labels, production predictions, or an independent accuracy claim.

Video alarms use only frozen visual scores and frame boundaries. The external check recomputes each reference score and verifies it against the original scored cells before measuring alarm performance. The additional external endpoint inspection selects only known severe cells. It cannot measure the rate of new errors.
