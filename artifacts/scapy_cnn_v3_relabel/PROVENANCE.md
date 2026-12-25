# scapy_cnn_v3_relabel — provenance

Promoted 2026-12-23 (Phase 0 of the Arm A integration goal).
This is a **promoted copy** of the Arm A model from the
§25 four-arm decomposition. The deployed artifact
`artifacts/scapy_cnn_v2/` was not modified.

## Source

- Source directory: `/private/var/folders/p4/_kmpxdk90cg0bg6v8dqmjssh0000gn/T/opencode/armA_model`
  (seed 42; sibling seeds 43–45 exist as `armA_model_s43`,
  `armA_model_s44`, `armA_model_s45`).
- Trainer: `ablation/scapy_cnn_train.py` with
  `--layout` = `deployed_layout.json` (built from
  `artifacts/scapy_cnn_v2/cnn_config.json` +
  `cat_mappings.pkl`).
- Training corpus: `vuln_synth_train` (content-relabeled
  fragments + synthetic Vulnerability Scan captures from
  the §22 rate ladder).
- Hyperparameters: baseline §22 set — per-pcap cap 5000,
  per-class cap 25000, val_fraction 0.10, epochs 40,
  patience 6, batch 256, lr 0.001, dropout 0.2, label
  smoothing 0.05, weight_power 0.5, `--cnn-input-len 256`,
  embedding 64, hidden 256,128.

## Configuration

Byte-identical to `artifacts/scapy_cnn_v2/`: same
`cnn_config.json` (45 numeric features, 13 classes, same
vocab/embedding dims), same `layout.pkl` numeric_cols and
classes. The only differences are the trained weights,
`results.json`, and the absence of calibrator files
(`calibrator*.pkl`) — the live stack falls back to the
uniform-T fallback (raw probabilities), matching the
raw-argmax evaluation footing.

## Offline evaluation (§25, custom evaluator footing)

Seeds 42–45, `pattern_holdout`, 82,850 rows, raw argmax
+ ARP override @0.5:

- Raw macro-13: 0.8383 ± 0.0039
- Override macro-13: 0.8559 ± 0.0046
- Vulnerability Scan raw F1 (seed-mean): 0.6002 — best
  of any model in the §25 chain.

For comparison, the deployed `scapy_cnn_v2` artifact on
the same footing: raw 0.7634 / override 0.7826 (§24).

## Status

Superseded 2026-12-24: the served default is now
`artifacts/scapy_cnn_v44_relabel/` (44-feature version of this model).
This directory is preserved intact as the 45-feature rollback; neither
`scapy_cnn_v3_relabel/` nor `scapy_cnn_v2/` is the current default
`--scapy-model-dir`.
