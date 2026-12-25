# scapy_cnn_v44_relabel — provenance

**Served model** (default in `run_live_flows.py` `SCAPY_MODEL_DIR`).
Promoted 2026-12-24, user-approved, per INVESTIGATION_LOG.md §39.

- Source: `gate44_model` (seed 42), trained on `vuln_synth_train`
  with `deployed44_layout.json` — the 45-feature layout minus
  `Flow Duration` (44 numeric features). All other columns,
  categoricals, payload branch, and hyperparameters unchanged
  from the 45-feature Arm A run.
- Why: `Flow Duration` is one of the two Dictionary Attack
  relabeling-gate thresholds (`<= 20,000` µs), so the
  45-feature model saw a direct input of its own labeling
  rule. Removing it costs −0.0008 raw / −0.0012 override
  macro-F1 (0.8375 ± 0.0027 / 0.8547 ± 0.0036, seeds 42–45,
  vs. 0.8383 ± 0.0039 / 0.8559 ± 0.0046 for the 45-feature
  version). Adopted on the §34 validity floor, not parity.
- Rollback: `artifacts/scapy_cnn_v3_relabel` (45-feature Arm A,
  seed 42) is preserved intact. Flip `SCAPY_MODEL_DIR` back
  to it. `artifacts/scapy_cnn_v2` (per-file) is untouched.
- Calibrator: `calibrator_isotonic.pkl`, per-class isotonic
  fit on the relabeled holdout (82,850 rows) by
  `fit_v44_calibrator.py` — the same in-sample diagnostic as
  at the Phase 4 cutover. Raw argmax remains the primary
  offline decision rule.
- Both footings (seed 42): relabeled holdout raw 0.8379;
  per-file holdout raw reported in INVESTIGATION_LOG.md §39
  results.
- Shadow default (repointed 2026-12-24, commit `1e6e1b3`):
  `artifacts/scapy_cnn_v44_perfile` (44-feature per-file model, matched
  except for labeling), shadow mode off by default.
