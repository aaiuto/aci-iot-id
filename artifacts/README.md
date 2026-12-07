# Deployed artifacts

This directory holds the trained model artifacts, the embedded knowledge graph,
and the committed test inputs that the deployed system loads at runtime. These
files are version-controlled on purpose: a fresh clone (and the Docker image)
must be runnable without retraining or regenerating anything. All other data
(raw captures, flow CSVs, RAG chunk stores, evaluation outputs) stays under
`Datasets/`, which is entirely gitignored.

Compatibility symlinks inside `Datasets/` (for example
`Datasets/scaler.pkl -> ../artifacts/flow_model/scaler.pkl`) keep untracked
local scripts working; they are not committed. Tracked code points here
directly.

## Layout

### `flow_model/` — deployed tshark CSV pipeline (10-class SimpleNN)

The production intrusion-detection stack: per-flow statistical features from
tshark-extracted CSVs, scored by a 10-class neural network with a per-class
temperature calibrator and an optional routing gate.

| File | What it is | Produced by |
|---|---|---|
| `intrusion_detection_model.pth` | Trained SimpleNN weights (10 classes) | `train_model.py` |
| `scaler.pkl` | Fitted feature scaler | `train_model.py` |
| `vocab_sizes.pkl` | Vocabulary sizes for embedding layers | `train_model.py` |
| `label_mapping.pkl` | Attack label to class-index map | `train_model.py` |
| `category_mapping.pkl` | Training-time categorical value-to-code maps | `train_model.py --dump-mapping` |
| `calibrator.pkl` | Deployed per-class temperature calibrator | `calibrate_model.py` |
| `routing.json` | Opt-in routing gate config (trust set, thresholds) | `data_prep/tune_routing.py` |
| `window_pcap_model_dst_cnn_v2.pth` | Windowed pcap CNN (dst-oriented) mirror model | `data_prep/train_window_pcap_cnn.py` |
| `window_pcap_model_dst_cnn_v2_calibrator.pkl` | Calibrator for the windowed mirror model | `calibrate_window_mirror_cnn.py` |

### `scapy_cnn_v2/` — deployed scapy payload-CNN bundle

The second production stack: raw payload bytes captured with scapy, scored by
a CNN. The deployed calibrator is `calibrator_isotonic.pkl` (per-class
isotonic, fit on train captures disjoint from the 455-capture holdout).

| File | What it is | Produced by |
|---|---|---|
| `model.pth` | Trained CNN weights | `ablation/scapy_cnn_train.py` |
| `scaler.pkl`, `layout.pkl`, `cat_mappings.pkl` | Preprocessing state | same |
| `cnn_config.json` | Architecture config (must match the weights) | same |
| `results.json` | Training/eval results recorded at train time | same |
| `calibrator_isotonic.pkl` | Deployed per-class isotonic calibrator | `fit_honest_isotonic.py` |
| `calibrator.pkl`, `calibrator_platt.pkl` | Temperature / Platt fallback calibrators the loader falls back to when no isotonic fit is present | `calibrate_scapy_cnn.py`, `calibrate_scapy_cnn_platt.py` |

### `knowledge/` — embedded knowledge graph

| File | What it is | Produced by |
|---|---|---|
| `kg.kuzu` | Kuzu embedded graph database (~97 MB): attack techniques, mitigations, CVE cross-references | `kg/build_cli.py` |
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
| `eval_holdout_v2.json` | Deployed holdout manifest (455 holdout pcaps / 30,322,347 flows, 13-class taxonomy); `Datasets/eval_holdout_v2.json` is a relative symlink to this file | `eval_pcap_flows.py build-holdout` against the v2 fragment-tree manifest |
| `recon.json` | Pcap-corpus manifest (3,059 captures: path, family, class, size, capture-time boundary) consumed by `data_prep/build_window_pcap_training.py` via `--recon`; committed so the fragment tree is rebuildable from the public corpus alone | Corpus scan of the public ACI-IoT pcaps cross-referenced with the attack timesheets |
| `routing_v14.json`, `routing_v15.json` | Routing configs loaded by `tests/test_scan_actor_route.py` | `data_prep/tune_routing.py` runs |

## Updating artifacts

Regenerate with the scripts listed above, then commit the changed files. Never
hand-edit binaries. The Docker image bakes this directory in (see
`.dockerignore` exceptions for `*.pkl` / `*.pth`), so an artifact update
requires an image rebuild to reach containerized deployments.
