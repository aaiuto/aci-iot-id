# Deployed artifacts

This directory holds the trained model artifacts, the embedded knowledge graph,
and the committed test inputs that the deployed system loads at runtime. These
files are version-controlled on purpose: a fresh clone (and the Docker image)
must be runnable without retraining or regenerating anything. All other data
(raw captures, flow CSVs, RAG chunk stores, evaluation outputs) stays under
`Datasets/`, which is entirely gitignored.

Tracked contents total ~131.5 MiB, of which `knowledge/kg.kuzu` is 92.4 MiB;
the model weights, calibrators, mappings, routing policy, ARP gate and test
inputs are ~39 MiB. The served pcap/live model is `scapy_cnn_v44_relabel/`
(44 numeric features); the other `scapy_cnn_*` directories are rollback /
shadow artifacts, not second serving defaults.

Compatibility symlinks inside `Datasets/` (for example
`Datasets/scaler.pkl -> ../artifacts/flow_model/scaler.pkl`) keep untracked
local scripts working; they are not committed. Tracked code points here
directly.

## Layout

### `flow_model/` — deployed netflow CSV pipeline (10-class SimpleNN)

The production intrusion-detection stack: per-flow statistical features from
the dataset's netflow CSV, scored by a 10-class neural network with a per-class
temperature calibrator and an optional routing gate.

| File | What it is | Produced by |
|---|---|---|
| `intrusion_detection_model.pth` | Trained SimpleNN weights (10 classes) | `train_model.py` |
| `scaler.pkl` | Fitted feature scaler | `train_model.py` |
| `vocab_sizes.pkl` | Vocabulary sizes for embedding layers | `train_model.py` |
| `label_mapping.pkl` | Attack label to class-index map | `train_model.py` |
| `category_mapping.pkl` | Training-time categorical value-to-code maps | `train_model.py --dump-mapping` |
| `calibrator.pkl` | Deployed per-class temperature calibrator | `calibrate_model.py` |
| `routing.json` | Routing config for the GUI routing stack (default on for pcap/live). Current contents: **empty `trusted_classes`**, `mirror_threshold` 0.95 (inert under the empty set), gate 30 s / ≥50 flows — the mirror never overrides a per-flow verdict; see `data_prep/routing.py` for the fail-closed code default | `data_prep/tune_routing.py` |
| `window_pcap_model_dst_cnn_v2.pth` | Destination-mirror window model: GRU window tokens fused with a 1D CNN over the anchoring flow's payload bytes (512-byte input) | `data_prep/train_window_pcap_cnn.py` |
| `window_pcap_model_dst_cnn_v2_calibrator.pkl` | Calibrator for the windowed mirror model | `calibrate_window_mirror_cnn.py` |

### Top level — ARP gate

| File | What it is | Produced by |
|---|---|---|
| `arp_gate.pkl` | Capture-level ARP detector gate (10 features, threshold 0.5, fit on train-split pcaps only; holdout AUC 0.9171) — used by the GUI shadow mode only | `fit_arp_gate.py` |
| `arp_gate_manifest.json` | Feature list, train-split counts, threshold and AUC for the gate above | `fit_arp_gate.py` |

### `scapy_cnn_v44_relabel/` — served scapy payload-CNN bundle

The production pcap/live stack (`SCAPY_MODEL_DIR` in `run_live_flows.py`):
raw payload bytes captured with scapy, scored by a CNN. Seed 42, trained on
content-relabeled `vuln_synth_train` with the 44-feature layout (`Flow
Duration` removed). The calibrator is `calibrator_isotonic.pkl` (per-class
isotonic fit on the relabeled holdout by `fit_v44_calibrator.py` — in-sample
for the calibrator; raw macro-13 0.8379 on the relabeled footing, 0.7527 on
the per-file footing, over the 82,850-row sample). See `PROVENANCE.md`.

| File | What it is | Produced by |
|---|---|---|
| `model.pth` | Trained CNN weights (44 numeric features, 13 classes) | `ablation/scapy_cnn_train.py` (promoted copy) |
| `scaler.pkl`, `layout.pkl`, `cat_mappings.pkl` | Preprocessing state | same |
| `cnn_config.json` | Architecture config (must match the weights) | same |
| `results.json` | Training/eval results recorded at train time | same |
| `calibrator_isotonic.pkl` | Per-class isotonic calibrator | `fit_v44_calibrator.py` |

### `scapy_cnn_v44_perfile/` — shadow model

Seed-42 per-file-labeled CNNMLP on the same 44-feature layout as the served
model (differing only in labeling), used as the GUI `--shadow` default. It
ships **no calibrator file**. See `PROVENANCE.md`.

| File | What it is | Produced by |
|---|---|---|
| `model.pth` | Trained CNN weights (44 numeric features, 13 classes) | 44-feature per-file baseline training (see `PROVENANCE.md`) |
| `scaler.pkl`, `layout.pkl`, `cat_mappings.pkl` | Preprocessing state | same |
| `cnn_config.json` | Architecture config (must match the weights) | same |
| `results.json` | Training/eval results recorded at train time | same |

### `scapy_cnn_v3_relabel/` — 45-feature relabeled rollback

The previous served model (Phase 4 cutover): same training corpus and
hyperparameters as the served model but with the 45-feature layout including
`Flow Duration`. Preserved intact as rollback; see `PROVENANCE.md`.

| File | What it is | Produced by |
|---|---|---|
| `model.pth` | Trained CNN weights (45 numeric features, 13 classes) | `ablation/scapy_cnn_train.py` (promoted copy) |
| `scaler.pkl`, `layout.pkl`, `cat_mappings.pkl` | Preprocessing state | same |
| `cnn_config.json` | Architecture config (must match the weights) | same |
| `results.json` | Training/eval results recorded at train time | same |
| `calibrator_isotonic.pkl` | Per-class isotonic calibrator | `fit_v3_calibrator.py` |

### `scapy_cnn_v2/` — pre-cutover scapy payload-CNN bundle

The original deployed stack, preserved as rollback: raw payload bytes
captured with scapy, scored by a CNN (45 numeric features, per-file labels).
Its calibrator is `calibrator_isotonic.pkl` (per-class isotonic, fit on
train captures disjoint from the 455-capture holdout).

| File | What it is | Produced by |
|---|---|---|
| `model.pth` | Trained CNN weights | `ablation/scapy_cnn_train.py` |
| `scaler.pkl`, `layout.pkl`, `cat_mappings.pkl` | Preprocessing state | same |
| `cnn_config.json` | Architecture config (must match the weights) | same |
| `results.json` | Training/eval results recorded at train time | same |
| `calibrator_isotonic.pkl` | Per-class isotonic calibrator | `fit_honest_isotonic.py` |
| `calibrator.pkl`, `calibrator_platt.pkl` | Temperature / Platt fallback calibrators the loader falls back to when no isotonic fit is present | `calibrate_scapy_cnn.py`, `calibrate_scapy_cnn_platt.py` |

### `knowledge/` — embedded knowledge graph

| File | What it is | Produced by |
|---|---|---|
| `kg.kuzu` | Kuzu embedded graph database (92.4 MiB): attack techniques, mitigations, CVE cross-references | `kg/build_cli.py` |
| `class_profiles.json` | Per-class attack profiles used by the RAG layer | `rag_system/class_mapper.py` build steps |

The Kuzu engine reads this at startup (`KG_PATH` env var overrides). A
`kg.kuzu.wal` file under `Datasets/rag_data/` is not part of the committed
database.

### `test_inputs/` — committed evaluation inputs

Small, stable inputs the unit tests and repro scripts load. Without these a
fresh checkout would pass locally but fail in CI.

| File | What it is | Produced by |
|---|---|---|
| `eval_holdout.json` | Eval holdout manifest (per-attack pcap/frame lists) | `data_prep/heldout_sampling.py` |
| `eval_holdout_v2.json` | Deployed holdout manifest (455 holdout pcaps / 30,322,347 flows, 13-class taxonomy); stage it into `Datasets/` by copying (see the main README) before running `evaluate` | `eval_pcap_flows.py build-holdout` against the v2 fragment-tree manifest |
| `recon.json` | Pcap-corpus manifest (3,059 captures: path, family, class, size, capture-time boundary) consumed by `data_prep/build_window_pcap_training.py` via `--recon`; committed so the fragment tree is rebuildable from the public corpus alone | Corpus scan of the public ACI-IoT pcaps cross-referenced with the attack timesheets |

## Updating artifacts

Regenerate with the scripts listed above, then commit the changed files. Never
hand-edit binaries. The Docker image bakes this directory in (see
`.dockerignore` exceptions for `*.pkl` / `*.pth`), so an artifact update
requires an image rebuild to reach containerized deployments.
