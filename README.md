# ACI-IoT Intrusion Detection (CS6399)

PyTorch intrusion detection for IoT network traffic, built on the ACI-IoT 2023
network-flow dataset. Each flow is classified into an attack class, each
verdict can be explained by a retrieval-augmented layer (MITRE ATT&CK
techniques, NVD vulnerabilities, CISA KEV, ATT&CK mitigations), and predicted
flows can be stored in a knowledge graph that answers attacker-centric
questions (top malicious sources, most-targeted hosts, recurring playbooks).

The project ships two model stacks, selected by data source:

- **CSV source** — a 10-class per-flow MLP with categorical port/protocol
  embeddings (the "tshark" set), trained on the 85-column netflow-derived
  flows, time-free (see the data caveat below).
- **PCAP / live source** — a 13-class **payload-CNN stack**: the per-flow
  model reads raw payload bytes through a 1D CNN branch fused with the MLP
  path (served artifact: `artifacts/scapy_cnn_v44_relabel`, 44 numeric
  features, `Flow Duration` removed; see
  [Model sets and the active configuration](#model-sets-and-the-active-configuration)),
  and the web console adds the **routing stack** on top — a
  destination-mirror window model plus a rule-based flood/scan gate,
  arbitrated per flow for the verdicts no single flow can produce.

Around the pipeline: a real-time web console (`gui/`), a RAG explanation
layer (`rag_system/`), a knowledge-graph engine (`kg/`, Neo4j with an
embedded Kuzu fallback), and full packaging (`pyproject.toml`, `Makefile`,
`Dockerfile`, a `pytest` suite in `tests/`, GitHub Actions CI).

## Getting started

This repository is a **codebase, not a packaged product**: it ships the
pipeline, the web console, the RAG/KG layers, the test suite and the **trained
artifacts** (~39 MiB of model weights, calibrators, mappings, the routing
policy and the ARP gate) **and the embedded knowledge graph** (92.4 MiB
`kg.kuzu` + `class_profiles.json`, ~0.42 MB — all under the committed
`artifacts/` directory; see [Data and trained artifacts](#data-and-trained-artifacts)
below). What it does **not** ship is the raw data itself (everything under
`Datasets/` is gitignored): you need the ACI-IoT dataset (or a capture) to run
anything end-to-end. The steps below assume a fresh machine.

### 1. Clone and install

```
git clone https://github.com/aaiuto/aci-iot-id.git CS6399 && cd CS6399
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[pcap,dev]"
```

Python **3.12** required. The `pcap` extra installs scapy (only needed for
`pcap` / `live` sources); the `dev` extra installs pytest. `make install`
installs requirements.txt + pytest (it does not do the editable install —
run the two `pip` lines yourself for that); `make test-fast` / `make test`
run the suite.

### 2. Verify the install (no data, no services, no GPU)

```
make test-fast      # fast subset (skips the headless-Chromium tests)
```

If the tests pass, the environment is sound. `make test` runs the full
suite; nothing here needs the datasets or any external service.

### 3. Get the data

The **trained artifacts and the embedded knowledge graph are committed**
in `artifacts/` (see [Data and trained artifacts](#data-and-trained-artifacts)) — no
training required to run inference. What is not in the repo is the raw data.
Three options:

- **Download the public ACI-IoT-2023 dataset** (see
  [Acquiring the data](#acquiring-the-data)) and extract it into `Datasets/ACI-IoT/`
  (~0.6 GB for the netflow CSV you need for CSV inference; the ~5 GB payload
  CSV and ~77 GB PCAP corpus are only needed for scapy training or for
  rebuilding the fragment tree behind the pcap-holdout evaluation).
- **Or download the external bundle archives** from the university Google Drive
  account (see [External data bundle](#external-data-bundle-out-of-band)): the
  ~253 MB minimal archive unlocks the console demo modes, the RAG fallback
  layer and the published evidence bundle; the ~38 GB full archive adds the
  corpus, the fragment tree and every rebuild source.
- **Or use the author's checkout** — copy `Datasets/` from a machine that has
  it.

The canonical evaluation set `Datasets/test_data.csv` (~107 MB) is
deliberately not in git either (a derived sample). Without it, run on the
raw CSV instead — inference does not need a pre-encoded split:

```
python run_live_flows.py Datasets/ACI-IoT/ACI-IoT-2023.csv --num-flows 2000
```

### 4. Run it

```
# Web console — on the raw dataset (trained tshark artifacts ship with the repo)
python -m gui --source csv Datasets/ACI-IoT/ACI-IoT-2023.csv

# Web console — simulated, from the pre-encoded eval set (not shipped; needs
# Datasets/test_data.csv from the author's checkout)
python -m gui --source csv Datasets/test_data.csv --coded-inputs

# CLI, per-flow inference (CSV)
python run_live_flows.py Datasets/ACI-IoT/ACI-IoT-2023.csv --num-flows 2000

# CLI, on a capture (needs scapy; sudo for non-loopback interfaces)
python run_live_flows.py capture.pcapng --num-flows 500
```

Then open **http://localhost:8787/** (the console prints the port on startup).
CSV runs use the tshark model; pcap/live runs the 13-class CNN stack. The
console's knowledge graph is auto-selected (Neo4j if reachable, else the
committed embedded Kuzu graph); RAG explanations for all 13 classes
work from the committed class profiles, and the vector store (external bundle)
adds fallback name queries for unknown labels (see
[RAG](#rag-explanation-layer-rag_system)).

### 5. Optional layers

- **Knowledge graph** — the embedded Kuzu graph (`artifacts/knowledge/kg.kuzu`)
  ships with the repo, so the console uses it out of the box. To rebuild it,
  run `python -m kg` (Neo4j if reachable, else embedded Kuzu). Neo4j needs
  `.env` with credentials (gitignored); see
  [Knowledge graph](#knowledge-graph-kg).
- **RAG** — verified ATT&CK/NVD/mitigation explanations per prediction. All
  13 classes are explained from the committed `class_profiles.json`,
  so explanations work with the repo alone; the vector store (external bundle)
  adds fallback name queries for unknown labels. Rebuild the store via the
  steps in [RAG](#rag-explanation-layer-rag_system). Predictions work without
  either.
- **Tests/docs** — `make test-fast`, `make test`, `make docs`.

## Project layout

| Path | Purpose |
| --- | --- |
| `model.py` | Model definition: MLP with an embedding layer per categorical column, shared port-range derivation, dataset adapters |
| `taxonomy.py` | The shared 13-class taxonomy + scan/cardinality class groups |
| `train_model.py` | Trains the tshark model (artifacts in `artifacts/flow_model/`) |
| `run_model.py` | Full evaluation of the tshark model + optional Neo4j graph population |
| `run_live_flows.py` | Per-flow inference on a capture (`.pcap`/`.pcapng`), an ACI-IoT CSV, or a live interface, with optional RAG + KG enrichment |
| `calibrate_model.py` | Fits a **per-class temperature** vector for the tshark model → `artifacts/flow_model/calibrator.pkl` (loaded for the csv path) |
| `fit_v44_calibrator.py` | The active scapy CNN per-flow calibrator for the served model: per-class isotonic fit on the relabeled holdout (82,850 rows, in-sample for the calibrator) → `artifacts/scapy_cnn_v44_relabel/calibrator_isotonic.pkl` |
| `fit_honest_isotonic.py` | Per-class isotonic calibrator for the rollback `scapy_cnn_v2` artifact: fit on train captures disjoint from the 455-capture holdout → `artifacts/scapy_cnn_v2/calibrator_isotonic.pkl` |
| `fit_v3_calibrator.py` | Per-class isotonic calibrator for the 45-feature rollback `scapy_cnn_v3_relabel` artifact (same relabeled-holdout footing as `fit_v44_calibrator.py`) |
| `calibrate_scapy_cnn.py`, `calibrate_scapy_cnn_platt.py` | Temperature / Platt fallback calibrators for the scapy CNN stack (the loader prefers isotonic, then Platt, then temperature) |
| `calibrate_window_mirror_cnn.py` | Per-class temperature for the CNN dst-mirror (loaded beside the checkpoint; fit/hold split by pcap) |
| `arp_gate.py`, `fit_arp_gate.py` | Capture-level ARP detector gate (10 features, fixed threshold 0.5, fit on train-split pcaps only) → `artifacts/arp_gate.pkl` + `artifacts/arp_gate_manifest.json`; used by the GUI shadow mode only |
| `live_traffic_gen.py`, `lo0_duplicate_check.py` | Loopback traffic generator and duplicate-flow check for live/shadow validation |
| `fit_honest_platt.py`, `fit_honest_temperature.py`, `fit_honest_methods.py` | Calibration **research only** — honest re-fits on train captures (disjoint from the 455-capture holdout); outputs land in `Datasets/outputs/` and are **not** loaded at runtime |
| `eval_metrics.py` | Shared metrics: per-class P/R/F1, confusion matrix, benign-vs-attack |
| `eval_pcap_flows.py` | Held-out pcap-flow evaluation harness: versioned splits, seeded 5 s-window samples, per-model rows (per-flow, mirror, final routed) |
| `repro.py` | Reproducibility helpers: seeded splits, provenance (`run` blocks), eval-split staleness checks |
| `text_utils.py` | Dependency-free text helpers shared by KG, RAG and routing |
| `rag_system/` | RAG explanation layer (see below) |
| `kg/` | Knowledge-graph engine (Neo4j, embedded Kuzu fallback) + builder (`python -m kg`) |
| `gui/` | FastAPI web console (WebSocket dashboard) — see [`gui/README.md`](gui/README.md) |
| `data_prep/` | Window/ensemble models, payload features, CNN trainers, the routing arbiter and flood gate (see below) |
| `ablation/` | Ablation/audit studies + the 13-class per-flow CNN trainer (`scapy_cnn_train.py`) |
| `tests/` | `pytest` test suite (`make test`; headless-Chromium tests marked `slow`) |
| `pyproject.toml` | Package metadata + dependencies + the `aci-iot-id` console script (the GUI) |
| `Makefile` | `make install`, `test`, `test-fast`, `docker-build`, `docker-run`, `docker-shell`, `docs`, `clean` |
| `Dockerfile` | Builds the container image that serves the dashboard (port `8787`, knowledge graph included) |
| `.env` | Local Neo4j credentials — gitignored, create it (see Neo4j below) |
| `artifacts/` | **Trained artifacts + embedded KG + committed test inputs** — version-controlled; a fresh clone runs without retraining (see [`artifacts/README.md`](artifacts/README.md)) |
| `Datasets/` | All raw data and generated outputs — entirely gitignored (uncommitted compatibility symlinks into `artifacts/` live here) |

Every path in the scripts is anchored to this project root, so the commands
below work from any working directory (e.g. `python CS6399/train_model.py`
from the parent folder).

## Data and trained artifacts

The code anchors both roots to the project directory: `Datasets/` is the data
root and `artifacts/` is the trained-artifact root (neither has an env-var
override), so the layouts below are what the pipeline expects. The **trained
artifacts** (~39 MiB —
model weights, calibrators, mappings, the routing policy and the ARP gate)
**and the embedded
knowledge graph** (`artifacts/knowledge/kg.kuzu`, 92.4 MiB, plus
`class_profiles.json`, ~0.42 MB) are committed under `artifacts/` so the repo is
runnable out of the box (full listing: [`artifacts/README.md`](artifacts/README.md)).
Everything under `Datasets/` is external to git — see
[Acquiring the data](#acquiring-the-data). Compatibility symlinks inside
`Datasets/` (e.g. `Datasets/scaler.pkl -> ../artifacts/flow_model/scaler.pkl`)
keep untracked local scripts working; they are not committed.
The RAG **vector store is not committed** (~430 MB, Chroma internals that
exceed the per-file limit) — see the RAG section for rebuilding it, or for the
out-of-band download link below.

| Path | Contents | Size |
| --- | --- | --- |
| `Datasets/ACI-IoT/ACI-IoT-2023.csv` | 85-column network flow features — the training data | ~0.6 GB |
| `Datasets/ACI-IoT/ACI-IoT-2023-Payload.csv` | Raw packet payloads (joined by flow) | ~5 GB |
| `Datasets/ACI-IoT/pcap_combined/` | The labeled PCAP corpus (~3,000 captures) | ~77 GB |
| `Datasets/attack-stix-data-master/` | STIX-encoded attack patterns (enterprise / ICS / mobile) | ~1.4 GB |
| `Datasets/nvd/` | NVD 2.0 annual CVE feeds + CISA KEV (`kev.json`; see RAG) | ~2.7 GB |
| `Datasets/raw_datasets/` | Raw NIST attack-dictionary PDFs (not used by the pipeline) | ~16 MB |

See `Datasets/ACI-IoT/ACI-IoT-2023-README.txt` for the dataset documentation.

### Acquiring the data

The ACI-IoT-2023 dataset is public (CC BY 4.0). Three equivalent sources:

- **Kaggle** — https://www.kaggle.com/datasets/emilynack/aci-iot-network-traffic-dataset-2023
  (requires a free Kaggle account; the download page lists `Timesheets/`,
  `pcap_combined/`, `ACI-IoT-2023-Payload.csv`, `ACI-IoT-2023.csv` and the
  dataset README)
- **IEEE DataPort** (canonical) — https://ieee-dataport.org/documents/aci-iot-network-traffic-dataset-2023
  (DOI 10.21227/qacj-3x32; same files: Labeled Netflow ~597 MB, Labeled Payload
  ~5.15 GB, PCAP Files ~32.27 GB as distributed, Attack Timesheets)
- **Army Cyber Institute** (official) — https://cyber.army.mil/Research/Research-Labs/Datasets/

Citation (CC BY 4.0): Nathaniel Bastian, David Bierbrauer, Morgan McKenzie,
Emily Nack, December 29, 2023, "ACI IoT Network Traffic Dataset 2023", IEEE
DataPort, doi:10.21227/qacj-3x32. Paper: E. A. Nack, M. C. McKenzie and
N. D. Bastian, "ACI-IoT-2023: A Robust Dataset for Internet of Things Network
Security Analysis", MILCOM 2024, doi:10.1109/MILCOM61039.2024.10773916.

**Where to put it.** Download and extract into the repo root so that the
paths resolve — the project expects the raw data at `Datasets/ACI-IoT/`, and
the corpus tools resolve captures at exactly
`Datasets/ACI-IoT/pcap_combined/Combined_Pcaps/`:

```
Datasets/ACI-IoT/ACI-IoT-2023.csv          # netflow (~0.6 GB)
Datasets/ACI-IoT/ACI-IoT-2023-Payload.csv  # payloads (~5.2 GB)
Datasets/ACI-IoT/pcap_combined/Combined_Pcaps/
    Benign Pcaps/  Brute Force Pcaps/  DoS_Pcaps/
    Recon Pcaps/   Spoofing Pcaps/     # ~77 GB corpus, 3,059 captures
```

The five family directory names contain spaces. If an extraction produces a
different nesting (e.g. `Combined_Pcaps/` directly under `ACI-IoT/`), move it
under `pcap_combined/` so the tree matches exactly.

**What you need for what** (the 77 GB+ total is not all required for a run):

- **Inference (netflow CSV)** — only `ACI-IoT-2023.csv` (~0.6 GB). The raw
  CSV is what you point `run_live_flows.py` / `python -m gui --source csv` at.
- **Inference (pcap / live)** — your own captures (no corpus needed); the
  `pcap_combined/` corpus is only for *training* the 13-class CNN stack and
  for rebuilding the fragment tree behind the pcap-holdout evaluation.
- **Training** — all three: netflow + payloads + `pcap_combined/`.

> **Do not** use the Hugging Face `knhn1004/aci-iot-2023-processed` derivative:
> it is a pre-standardized re-processing (71 numeric features, 11 classes,
> IPs/ports/flow-IDs/timestamps removed), not the 85-column raw dataset the
> pipeline consumes — it will not match the training schema.

**The trained artifacts ARE in the repo** (~39 MiB, committed): for the tshark
path — `artifacts/flow_model/intrusion_detection_model.pth` + `scaler.pkl` +
`vocab_sizes.pkl` + `label_mapping.pkl` + `category_mapping.pkl` +
`calibrator.pkl`; for pcap/live — the served `artifacts/scapy_cnn_v44_relabel/`
(44 features) plus the rollback `artifacts/scapy_cnn_v3_relabel/` (45 features,
relabeled) and `artifacts/scapy_cnn_v2/` (45 features, per-file labels),
`artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth` + `routing.json`, and
`artifacts/arp_gate.pkl`. The **embedded
knowledge graph** is also committed (92.4 MiB `artifacts/knowledge/kg.kuzu` +
`class_profiles.json`, ~0.42 MB); the RAG **vector store is not** (~430 MB of
Chroma internals — rebuild via the steps in the RAG section, or use the
Neo4j backend). If you replace the weights with retrained ones, run the
training steps yourself (see [Training](#training)) — hours of compute and the
full raw data.

### External data bundle (out of band)

The raw dataset is public, but two curated archives ship out of band from the
university Google Drive account so a retrieval never requires re-running
multi-hour jobs or re-downloading the corpus:
**https://drive.google.com/drive/folders/1ay4KM9oP1L1mKQVj0q6TR_ntdRCO705G?usp=sharing**
(shared to anyone with the link; the folder holds `cs6399_minimal_datasets.tar.gz`
and `cs6399_datasets.tar.gz`). Both archives carry `Datasets/...`-rooted paths:
extract each from the repo root and it recreates the tree in place. The minimal
archive is an exact subset of the full one, so extracting both, in either
order, is harmless.

| Archive | Size | Contents | Unlocks |
|---|---|---|---|
| `cs6399_minimal_datasets.tar.gz` | 267 MB compressed, ~543 MB extracted (rebuilt 2026-12-25) | `test_data.csv`, the RAG `vector_store/`, the served-model evidence bundle `Datasets/outputs/pcap_flow_eval_v44/` (the Dec 24 `eval_pcap_flows.py evaluate` run against `scapy_cnn_v44_relabel`), and the baseline model deps that `eval_pcap_flows.py` resolves from the data tree (`real-data-idle/scapy_full_allw/`, `window_pcap_model_dst.pth` + calibrator — the plain-GRU rollback row) | Everything except the pcap-holdout evaluation and the rebuild chains (table below) |
| `cs6399_datasets.tar.gz` | 41 GB compressed, ~95 GB extracted (rebuilt 2026-12-25) | Everything in the minimal archive, plus: the 3,059-capture corpus (~77 GB), the v2 fragment tree (2.7 GB), netflow and payload CSVs, `Timesheets/`, the dataset README, STIX/NVD rebuild sources, `Datasets/eval_holdout_v2.json`, the training layouts (`real-data/deployed44_layout.json`, `pattern_layout.json`, `pcap_training_layout.json`), the relabeled training tree `real-data/pattern_train/` (4.2 GB), the relabeled holdout `real-data/pattern_holdout/` (703 MB), and the synthetic-overlay tree `real-data/vuln_synth_train/` (the `pattern_train` tree plus 18 synthetic Vulnerability Scan fragments) | The pcap-holdout evaluation immediately, every rebuild chain, and reproduction of the served 44-feature model and its calibrator; no public download required |

Checksums of the 2026-12-25 rebuilds (verify with `shasum -a 256` after download):

```
4c1eb526045e7687151694011c70c9569f905a77caf1802c2f001a67d557d6b1  cs6399_minimal_datasets.tar.gz
c112c712fda311846486eb5dc08d7b155466e3da998ac1ed89e2b6f212094f85  cs6399_datasets.tar.gz
```

```
tar -xf cs6399_minimal_datasets.tar.gz   # from the repo root
tar -xf cs6399_datasets.tar.gz           # same rule; a superset of the above
```

**What works with what** (what each entry point resolves at runtime):

| Capability | Data required |
|---|---|
| Install verification (`make test-fast` / `make test`), imports | Nothing; repo only |
| Knowledge-graph queries and the console situation panel | Nothing; the embedded Kuzu graph is committed |
| Per-flow inference on the raw ACI-IoT CSV (CLI and console csv mode) | The public netflow CSV (~0.6 GB), via [Acquiring the data](#acquiring-the-data) |
| RAG explanations for all 13 classes | Nothing; the committed `class_profiles.json` covers them. The vector store (minimal archive) adds fallback name queries for unknown labels |
| Console `--coded-inputs` mode and the published test-split demos | Minimal archive (`test_data.csv`) |
| The evidence bundle cited for the headline numbers (`Datasets/outputs/pcap_flow_eval_v44/`) | Minimal archive |
| pcap/live inference on your own captures (CLI and console) | Nothing; the CNN stack is committed (the `pcap` extra provides scapy) |
| Pcap-holdout evaluation (the headline numbers) | Full archive: the v2 fragment tree plus `Datasets/eval_holdout_v2.json`. `evaluate` also resolves the baseline model deps from `Datasets/`, which both archives carry |
| Reproducing the served 44-feature model / refitting its calibrator | Full archive: `real-data/pattern_train/` + `real-data/vuln_synth_train/` + `deployed44_layout.json` (training), `real-data/pattern_holdout/` (calibrator refit via `fit_v44_calibrator.py --pattern-holdout`) |
| Rebuilding the fragment tree or corpus from public data, rebuilding the RAG store from sources, retraining | Full archive: corpus, payload CSV, chunks, STIX/NVD sources. Multi-hour jobs |

Everything the models need (trained artifacts, embedded KG, class profiles,
`recon.json`, holdout manifests) ships with the repo under `artifacts/`; the
public dataset files mirrored in the full archive are a convenience. The
derived eval set `Datasets/test_data.csv` (~107 MB) is not in git; without it,
run on the raw CSV as shown above.

## Model sets and the active configuration

The pipeline supports **three feature representations of the ACI-IoT
taxonomy**, selected with `--model-set` (`auto` picks by source):

| Set | Trained on | Classes | Where it's used |
| --- | --- | --- | --- |
| **tshark** | netflow-derived 85-column flows | 10 (Benign + 9) | `csv` source (the default) |
| **scapy** | reassembled capture flows; payload bytes through a 1D-CNN branch fused with the MLP path | 13 (adds Host Discovery, ARP Spoofing, UDP Flood) | `pcap` / `live` sources (the default) |
| **expanded** | tshark + 13 hand-crafted payload features | 10 | explicit `--model-set expanded` |

`auto` (the default) resolves to the time-free tshark model for `csv` and the
13-class payload-CNN scapy set for `pcap`/`live` (served artifacts in
`artifacts/scapy_cnn_v44_relabel/` — seed 42, content-relabeled
`vuln_synth_train`, 44 numeric features with `Flow Duration` removed so the
Dictionary Attack relabeling gate no longer uses a model input; see
`artifacts/scapy_cnn_v44_relabel/PROVENANCE.md`). The 45-feature
`artifacts/scapy_cnn_v3_relabel/` is the rollback for the previous served
model and `artifacts/scapy_cnn_v2/` (45 features, per-file labels) is the
pre-cutover rollback.

> Naming note: "tshark" is internal build-time shorthand for the dataset's
> netflow CSV, whose README names no extraction tool; the name is kept only as
> an identifier (CLI values, artifact paths).

The full 13-class taxonomy (`taxonomy.py`): Benign, DNS Flood, Dictionary
Attack, ICMP Flood, OS Scan, Ping Sweep, Port Scan, SYN Flood, Slowloris,
Vulnerability Scan, Host Discovery, ARP Spoofing, UDP Flood. The 10-class
tshark set is the first ten.

### Confidence calibration

- **tshark:** `calibrate_model.py` fits **one temperature per class** (grid
  search over top-1 ECE, plus a scalar geometric-mean fallback) on the
  held-out test split → `artifacts/flow_model/calibrator.pkl`; `--no-calibration` opts
  out. A calibrator only makes *existing* confidence honest — it cannot
  detect genuinely out-of-distribution inputs.
- **scapy per-flow:** the loader (shared by `run_live_flows.py` and the GUI)
  prefers, next to the model artifacts, a **per-class isotonic** calibrator
  (`calibrator_isotonic.pkl`) over a **per-class Platt** fit
  (`calibrator_platt.pkl`) over the **per-class temperature**
  (`calibrator.pkl`); a uniform `T=8` is the last-resort fallback. The served
  `scapy_cnn_v44_relabel` ships only the isotonic file, produced by
  `fit_v44_calibrator.py` on the relabeled holdout (82,850 rows) — in-sample
  for the calibrator: raw macro-13 0.8379 → calibrated 0.8436, ECE
  0.0874 → 0.0057 (raw argmax remains the primary offline decision rule).
  The rollback `scapy_cnn_v2` isotonic fit comes from
  `fit_honest_isotonic.py` on train captures disjoint from the 455-capture
  holdout; `scapy_cnn_v44_perfile` ships no calibrator file.
- **window mirror:** `calibrate_window_mirror_cnn.py` replays the held-out
  rows through the windower, re-forwards the CNN mirror for raw logits, and
  fits a constrained per-class temperature on a **pcap-level** fit/hold
  split → `artifacts/flow_model/window_pcap_model_dst_cnn_v2_calibrator.pkl`, which the
  mirror loader picks up beside the checkpoint. If the mirror is refit,
  re-run `data_prep/tune_routing.py` so `artifacts/flow_model/routing.json` stays in
  step with the new confidence scale.

> **Data caveat — the CSV's `Idle *` columns are timestamps, not durations.**
> `ACI-IoT-2023.csv` stores epoch-nanosecond packet timestamps in the four
> `Idle Mean/Std/Max/Min` columns rather than inter-arrival durations, and
> the labels are campaign *time windows* (Ping Sweep 09:06–11:03, OS Scan
> 11:05–12:08, …). The tshark and expanded checkpoints are
> **time-free** (trained without those columns; the scapy models' `Idle *`
> are real durations, and the pcap/live path mean-imputes them anyway). If you
> retrain from the CSV, keep passing
> `--drop-features "Idle Mean,Idle Std,Idle Max,Idle Min"` (or
> `--drop-features "Idle Mean,Idle Max"` for `data_prep/train_expanded.py`),
> and audit the result with
> `python ablation/time_feature_audit.py --artifacts-dir artifacts/flow_model --eval-csv
> Datasets/test_data.csv` (record: `Datasets/outputs/time_audit/report.md`).

## Training

```
python train_model.py --batch_size 64 --lr 0.001 --epochs 20 --seed 42
```

`--out-dir DIR` redirects the whole artifact set to a scratch directory so an
experimental retrain never touches the `artifacts/` files, and
`--drop-features "A,B"` excludes named numeric columns from the profile
(`data_prep/train_expanded.py` takes both too). Both default off.

All randomness is seeded with `--seed` (default 42): Python, NumPy, PyTorch
(including DataLoader shuffling and weight init), plus deterministic cuDNN /
cuBLAS settings on CUDA. Splits are stratified and seeded. Every training run
writes a `train_manifest.json` (code commit, library versions, CLI config,
seed, split statistics) to `Datasets/outputs/`, next to the saved test split
and independent of `--out-dir`, so a checkpoint can be traced back to its
exact run.

`--dump-mapping` skips training: it re-derives the categorical value→code
maps from the raw dataset, verifies them against the saved artifacts (vocab
sizes and label mapping), and writes `artifacts/flow_model/category_mapping.pkl` — the
file the inference scripts use to encode new data with exactly the codes the
model learned. `--force` writes the file even if the saved artifacts disagree
(the trained weights may then not match it).

Pipeline:

1. Drops `Flow ID`, `Timestamp`, `Connection Type` from the model inputs
   (IP addresses are kept in the dataset but not fed to the model — every IP
   is treated as unseen).
2. Keeps only classes with ≥1000 samples → 10 classes (the ≥1000-sample
   filter is deliberate: sparser classes are too unreliable to train and can
   never be detected).
3. Adds standardised numeric features, `Src Port Range` and `Dst Port Range`
   — the IANA buckets of the raw source/destination ports (0 = ephemeral
   49152–65535, 1 = registered 1024–49151, 2 = well-known 0–1023,
   3 = unassigned) — derived from the *raw* ports before they are collapsed
   to embedding codes. This is one shared function
   (`model.derive_src_port_range`) used by training **and** every inference
   path. Live and reassembled traffic is dominated by ephemeral client ports
   the model never trained on (those fall to the unseen token, code 0, which
   carries ~no decision weight); the range buckets give such flows *real*
   signal a port embedding alone does not expose (a reflected/spoofed source
   from a well-known or registered port reads distinctly, a normal client
   reads as ephemeral).
4. Encodes `Src Port` / `Dst Port` / `Protocol` as embeddings (vocab sizes
   persisted in `artifacts/flow_model/vocab_sizes.pkl`: 32,811 / 65,537 / 4);
   standard-scales the numeric features. The tshark profile is
   **54 numeric features** — 52 dataset-derived columns (time-free: the four
   epoch-timestamp `Idle *` columns dropped, see the caveat above) +
   `Src Port Range` + `Dst Port Range`.
5. Balances the training set by undersampling to the smallest class; seeded
   stratified 80/20 train/test split. `Datasets/test_data.csv` (245,738 rows,
   pre-encoded) is the published evaluation set;
   `python run_model.py --test-data <csv>` scores a retrained checkpoint on
   its own fresh split, and evaluating a fresh split against an older
   checkpoint prints a stale-split warning.

Training runs on the Apple GPU (MPS) when available; inference runs on CPU.

### Window, ensemble and CNN models (`data_prep/`, `ablation/`)

These train the second model in the ensemble, its CNN counterparts, and the
supporting layers. None of them modify the single-model pipeline.

| Script | Produces |
| --- | --- |
| `data_prep/build_pcap_corpus.py` | The scapy-reassembled PCAP training corpus (uses the same flow reassembler as live inference so training rows match live flow shapes) |
| `data_prep/build_window_pcap_training.py` | Windowed sequence features for the window model |
| `ablation/scapy_cnn_train.py` | The **13-class per-flow payload CNN** (default `--out-dir` is `Datasets/real-data-idle/scapy_cnn_model`; the committed `artifacts/scapy_cnn_*` directories are promoted copies — do not train into them) |
| `data_prep/train_window_pcap_cnn.py` | The **13-class dst-mirror window CNN** (in `artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth`) |
| `data_prep/train_expanded.py` | The **expanded** model (tshark + 13 payload features) |
| `data_prep/routing.py` | The two-model **routing arbiter** (per-flow + confidence-gated mirror + flood gate) |
| `data_prep/flood_gate.py` | The rule-based **flood/scan gate** (population counts, protocol/payload uniformity, endpoint fan-out) |
| `data_prep/tune_routing.py` | Fits the router trust policy on train-pool data only → `artifacts/flow_model/routing.json` (never tunes on the holdout) |
| `data_prep/scan_actor.py` | Source-keyed (Src IP, Protocol) actor features for scan/sweep detection |
| `data_prep/payload_features.py` | The 13 payload-derived features for the expanded model |
| `data_prep/window_mirror.py`, `window_mirror_cnn.py`, `window_rnn.py` | Window-model definitions + aggregation logic |

Window trainers use seeded, host-disjoint 80/20 splits. If a scan/flood class
has too few distinct victims (or sources) for a holdout, that class is split
at row level instead and the fallback is printed and recorded in the results
JSON — otherwise its recall would be measured on zero test windows. Results
JSON files also include a `run` provenance block (commit, library versions,
seed, paths). All CNN trainers exclude every pcap in the holdout via the
`_file` column.

## Inference & evaluation

```
python run_model.py --samples 1000
```

- Full evaluation pass over the test set (245,738 rows): per-class
  precision / recall / F1, macro & weighted F1, overall accuracy, and a
  benign-vs-attack breakdown — printed to the console.
- Saves `Datasets/outputs/confusion_matrix.png` and
  `Datasets/outputs/metrics.json` (including a `run` block with git commit,
  library versions, evaluation split, and a warning if that split is stale).
- Predicts `--samples` random test flows. If Neo4j is reachable, saves them
  as `FLOW` edges (batched `UNWIND` queries, one per 500 rows) and prints the
  top malicious sources and most-targeted IPs.

### Pcap-flow holdout evaluation

To evaluate the models on ACI-IoT pcaps reassembled into flows:

```
python eval_pcap_flows.py build-holdout     # writes a versioned holdout manifest
python eval_pcap_flows.py evaluate          # default 10k flows/class, seed 20261121
```

`evaluate` scores whichever manifest `--holdout` names; the default is the
reference holdout (`Datasets/eval_holdout_v2.json`, committed under
`artifacts/test_inputs/`). `build-holdout` is only for regenerating a manifest
from the fragment tree, so on a fresh checkout skip it and stage the committed
manifest instead (see below).

The harness creates a deterministic, pcap-level 15% holdout from the full
`Datasets/real-data/window-training-payload-v2/` corpus, then draws a seeded
sample of whole 5-second windows so the sequence model sees realistic flow
cohorts. It scores per-flow and window verdicts on the same flows: scapy
per-flow, tshark 10-class per-flow, the dst-mirror window verdict (per flow
and per unique window), and the final routed label; `--scapy-cnn-dir` /
`--mirror-cnn` / `--routing-config` point it at the 13-class CNN
stack.
Outputs go to `Datasets/outputs/pcap_flow_eval*/` (`report.md`,
`metrics.json`, `predictions.parquet`, per-row confusion matrices). Use
`--cap-per-class` / `--labels` for a cheap smoke run.

The headline KPI is `harmonized_macro13`, which averages F1 over the same 13
classes for every row (unnameable classes score 0); native `macro_f1` is not
comparable across different taxonomies. The reference holdout is
`Datasets/eval_holdout_v2.json` (455 pcaps / 30,322,347 flows). The manifest is
committed at `artifacts/test_inputs/eval_holdout_v2.json`; a fresh checkout has
no `Datasets/` yet, so `mkdir -p Datasets` and copy or symlink the manifest
there before running the commands below.

#### Reproducing the headline numbers from raw data

The public dataset alone is enough to rebuild the evaluation corpus and
reproduce the numbers above. Step 1 is a multi-hour scapy job over the ~77 GB
pcap corpus; the builder is resume-safe, so an interrupted run continues where
it stopped:

```
# 1. Build the fragment tree from every capture in the corpus
python data_prep/build_window_pcap_training.py \
    --recon artifacts/test_inputs/recon.json \
    --pcaps-root "$PWD/Datasets/ACI-IoT/pcap_combined/Combined_Pcaps" \
    --out-dir Datasets/real-data/window-training-payload-v2

# 2. Stage the reference holdout manifest
mkdir -p Datasets
cp artifacts/test_inputs/eval_holdout_v2.json Datasets/

# 3. Score the committed stack (defaults: seed 20261121, 10k flows/class)
python eval_pcap_flows.py evaluate \
    --holdout "$PWD/Datasets/eval_holdout_v2.json" \
    --scapy-cnn-dir artifacts/scapy_cnn_v44_relabel \
    --mirror-cnn artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth \
    --routing-config artifacts/flow_model/routing.json
```

Step 1 consumes `recon.json`, the corpus manifest (3,059 captures with family,
class and boundary metadata) committed under `artifacts/test_inputs/` precisely
so the tree can be rebuilt without an author checkout. Expected result for the
served model on the reference holdout (82,850 scored flows, 10k-per-class cap,
seed 20261121): raw macro-13 **0.8379** on the relabeled footing and **0.7527**
on the per-file footing (seed 42; calibrated relabeled macro-13 0.8436,
in-sample for the calibrator — see [Confidence calibration](#confidence-calibration)).
The earlier 84.18% accuracy / harmonized macro13 **0.7336** figures belong to
the pre-cutover `scapy_cnn_v2` per-file footing, not the served model.

`evaluate` always loads the plain baseline scapy row from
`Datasets/real-data-idle/scapy_full_allw/` (`SCAPY_BASELINE_MODEL_DIR` in
`run_live_flows.py`); `--scapy-cnn-dir` is opt-in and adds the CNN rows.
When `--mirror-model` is omitted the dst-mirror defaults to the committed CNN
mirror `artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth` (loaded via
`load_window_mirror`); pass the plain GRU checkpoint explicitly only for the
plain-stack rollback row. The baseline directory ships in the external bundle
archives; a checkout without it fails when loading the baseline row. The
report's cross-reference lines (`Datasets/outputs/metrics.json`,
`window_mirror_results.json`) are informational and simply render as
unavailable.

### The 13-class CNN stack (pcap/live)

```
# 13-class per-flow CNN (write to a scratch dir; deployed dirs are promoted copies)
python ablation/scapy_cnn_train.py \
  --frag-root Datasets/real-data/window-training-payload-v2/flows \
  --holdout "$PWD/Datasets/eval_holdout_v2.json" \
  --out-dir Datasets/real-data-idle/scapy_cnn_model
# 13-class dst-mirror CNN
python data_prep/train_window_pcap_cnn.py \
  --frag-root Datasets/real-data/window-training-payload-v2/flows \
  --holdout "$PWD/Datasets/eval_holdout_v2.json" \
  --out artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth
python fit_v44_calibrator.py                         # active per-flow calibrator (served model)
python calibrate_window_mirror_cnn.py                # mirror temperature calibrator
# headline numbers
python eval_pcap_flows.py evaluate \
  --holdout "$PWD/Datasets/eval_holdout_v2.json" \
  --scapy-cnn-dir artifacts/scapy_cnn_v44_relabel \
  --mirror-cnn artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth \
  --routing-config artifacts/flow_model/routing.json
```

**Headline results** for the served model `scapy_cnn_v44_relabel` (seed 42) on
the reference holdout `Datasets/eval_holdout_v2.json` (455 captures; 82,850
scored flows at a 10k-per-class cap, seed 20261121): raw macro-13 **0.8379**
on the relabeled footing and **0.7527** on the per-file footing; the
holdout-fitted isotonic calibrator gives 0.8436 (in-sample, ECE 0.0874 →
0.0057). The pre-cutover `scapy_cnn_v2` per-file figures (84.18% accuracy,
harmonized macro13 **0.7336**, weighted F1 **0.8340**, attack F1 **0.9227**)
are historical and are not the served model's numbers.

### Neo4j (optional)

The script expects a local Neo4j server. Create a `.env` file in the project
root (gitignored):

```
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=<your password>
```

On startup `run_model.py` drops and recreates the `aci-iot` database
(creating databases requires the Enterprise edition, e.g. the
`neo4j/neo4j:enterprise` Docker image). If the server is unavailable, the run
continues without graph storage.

## Live, real-capture & simulated flow inference

`run_live_flows.py` runs the per-flow model on traffic outside the fixed test
split, with three sources and the same optional RAG explanation as
`rag_system/run_inference_with_rag.py` (`--no-rag` for model output only):

```
# Simulate: stream the full 1.2M-row training capture (stops after 2000 flows)
python run_live_flows.py Datasets/ACI-IoT/ACI-IoT-2023.csv --num-flows 2000

# Recorded: a real capture — the positional file's extension picks the source
python run_live_flows.py capture.pcapng --num-flows 500

# Live: real-time, first 10 classified flows, loopback only, no RAG
python run_live_flows.py --source live --interface lo0 --num-flows 10 --no-rag

# Validate against the pre-encoded test split, no RAG
python run_live_flows.py Datasets/test_data.csv --coded-inputs --num-flows 8 --no-rag
```

- `--source` is inferred from the file extension (`.pcap` / `.pcapng` →
  pcap, anything else → csv) unless passed explicitly; `live` is never
  inferred (it takes no file) and must be requested by name. `--num-flows 0`
  means "all flows" (for live: until Ctrl+C).
- **csv source** streams the file in `--batch` chunks (default 4096), so a
  multi-GB CSV uses flat memory. Raw CSVs are encoded with
  `artifacts/flow_model/category_mapping.pkl` (see Training); `--coded-inputs` skips the
  mapping for files whose categorical columns already hold training-time
  codes (e.g. `Datasets/test_data.csv`).
- **pcap source** reassembles TCP flows from the capture into the model
  features (60 s idle timeout, 5 000 packets per flow; default batch 250).
  The whole capture is read into memory, and it requires `pip install scapy`
  (shared with the live source).
- **live source** sniffs a network interface in real time and classifies each
  flow **as it closes** — a flow closes when it has seen no packet for 60 s
  (checked every 1 s sniff round) or hits 5 000 packets. `--interface` picks
  the interface (default: the one holding the default route, e.g. `en0` on
  macOS); `--filter` takes a BPF expression (e.g. `tcp port 80`). Requires
  `pip install scapy`; on macOS and Linux a non-loopback interface typically
  needs root, i.e. run with `sudo` (loopback `lo0` does not). Ctrl+C closes
  whatever is still open, runs one final batch, and prints a summary.
- `--kg` (with `--sessions`, on by default when `--kg` is set) additionally
  attaches knowledge-graph context and writes per-source-IP session paths
  into the KG (see Knowledge graph below).

Feature caveats, capture paths only — pcap and live share the same pipeline
(csv rows are in-distribution by construction, so none of this applies to
them):

- Inter-arrival and active-time features are emitted in **microseconds** —
  the unit the dataset uses; scapy timestamps are seconds.
- Eight bulk bookkeeping columns a raw capture cannot reproduce (the four
  `Idle *` and four `Subflow *` columns) are imputed with their training
  mean (z = 0, neutral to the model) instead of zero, which the scaler would
  turn into extreme z-scores.
- Scaled features are clipped to |z| ≤ 10 to bound the rare genuinely
  out-of-range value.
- Flow ports outside the training vocabulary map to **code 0** (the unseen
  slot every embedding table reserves) and are kept, not dropped — a real
  capture loses roughly half its source ports to the 32,811-entry training
  vocabulary otherwise. The OOV count is reported separately from
  NaN-feature drops.
- A 1-packet SYN is numerically almost identical to the median Benign flow
  (1 packet, 0 bytes), and flood *rate* is not a per-flow feature — so
  expect most lone-SYN flows from a flood capture to come back Benign. The
  model discriminates on the multi-packet attack flows; population-level
  verdicts come from the routing stack in the web console (below).

The **live** source applies the same feature pipeline as the pcap source
(microsecond units, mean-imputed `Idle *` / `Subflow *` columns, ±10σ clip,
category mapping with out-of-vocabulary ports folded to code 0) — only the
flow-closing mechanism differs: time-driven in real time, rather than driven
by the next packet.

## Web console (`gui/`)

A FastAPI + WebSocket dashboard that runs the *same* inference pipeline and
presents it in a browser — [`gui/README.md`](gui/README.md) is the full
reference. Start it with:

```
# Simulated: stream the pre-encoded test split
python -m gui --source csv Datasets/test_data.csv --coded-inputs

# Real-time (needs scapy; sudo on a non-loopback interface)
sudo python -m gui --source live --interface en0

# A recorded capture
python -m gui --source pcap capture.pcapng
```

Then open **http://localhost:8787/**. CSV runs use the tshark model; pcap/live
runs the 13-class CNN stack.

**The routing stack** — this is where the dual-model ensemble lives (the
CLI above stays per-flow). For pcap/live it is **on by default**
(`--no-routing-v2` disables it): a destination-mirror window model (groups
flows by the *destination* over a sliding window) plus the rule-based
flood/scan gate, with an arbiter that picks the final verdict. The mirror's
trusted set is currently **empty** — in `artifacts/flow_model/routing.json`
and in the code default (`TRUSTED_OVERRIDE_CLASSES_MIRROR = set()`,
fail-closed; `--routing-config` to override, `''` for the built-in
defaults), because re-evaluation of the promoted CNN stack found no class
where the mirror beats the per-flow model. The mirror therefore supplies
group metadata and an untrusted window suggestion but never overrides a
per-flow verdict; the flood gate (30 s window, ≥50 flows) is the layer that
can override benign verdicts. `--flood-gate` is redundant while routing is
on (the gate is enabled whenever `--routing-v2` is); it only matters with
`--no-routing-v2`. `--flood-gate-window` and `--flood-gate-min-flows` tune
it. The console renders window-scoped verdicts as two-scope "group" cards.

**Shadow mode** — `--shadow` (default off) loads a second model alongside
the served one and logs side-by-side predictions plus ARP-gate firings;
served output is unchanged. The default shadow is
`artifacts/scapy_cnn_v44_perfile` (44 features, per-file labels — matched
to the served model except for labeling; `--shadow-model-dir` overrides).
Shadow requires `artifacts/arp_gate.pkl` (fixed threshold 0.5; see
`fit_arp_gate.py`); if the gate artifact is missing or unreadable, shadow
is disabled and the console continues normally.

Other useful flags: `--port` (8787), `--host` (0.0.0.0), `--num-flows`
(1000), `--kg` / `--no-kg`, `--rag` / `--no-rag`, `--no-calibration`,
`--playback-speed`, `--model-set tshark|scapy|expanded|auto`,
`--scapy-model-dir`, `--coded-inputs`, `--flow-model node|relationship`,
`--dual-write`, `--seconds` (live only). The
console is served from `gui/static-htmx/` (HTMX + Alpine.js, both vendored
locally so it works offline); the shared DOM-free view logic lives in
`gui/static/js/core.js`. The knowledge graph is auto-selected (Neo4j if
reachable, else embedded Kuzu).

## RAG explanation layer (`rag_system/`)

A retrieval-augmented layer that explains the model's predictions. It keeps
three vector collections in one Chroma database — MITRE ATT&CK techniques
(from the STIX data), NVD vulnerability records (the DoS-relevant subset of
the National Vulnerability Database), and ATT&CK mitigations (defensive
controls) — and maps each class label to verified reference entries **and**
applicable mitigations **at build time** with a local LLM, so inference just
reads a cached profile — no LLM call or vector query per flow.

The mapping mirrors what a human does when asked "what is Slowloris?":
resolve the name into a definition (LLM *expand*), search the knowledge base
with it (vector *retrieve* from each selected collection), and check the hits
actually match (LLM *verify*). An entry — technique or vulnerability record —
is attached only if the LLM confirms it with verbatim evidence and confidence
≥ `--confidence-threshold` (0.7); instance-of relationships count (a SYN
flood class is an instance of a network-flood technique). If nothing survives
verification, the class is marked **abstained** — the runtime reports that
honestly instead of forcing a match. A fourth stage (mitigate) then has the
LLM pick the ATT&CK defensive controls that apply to the class from the
mitigations collection; if the LLM call fails or rejects every candidate, the
mapper falls back to the ATT&CK `mitigates` graph of the verified techniques,
so a profile always carries some MITRE-curated advice.

| File | Purpose |
| --- | --- |
| `rag_system/stix_chunker.py` | Parses `Datasets/attack-stix-data-master/` STIX bundles into one chunk per technique → `Datasets/rag_data/chunks/stix_chunks.json` (1,166 techniques: enterprise / ICS / mobile) |
| `rag_system/nvd_chunker.py` | Parses the NVD 2.0 CVE feeds into one chunk per CVE; relevance filter keeps DoS-relevant records (DoS-family CWE or attack keywords) → `Datasets/rag_data/chunks/nvd_chunks.json` |
| `rag_system/mitigation_chunker.py` | Parses the STIX bundles' `course-of-action` objects into one chunk per live mitigation (deprecated/revoked skipped; ~108) |
| `rag_system/embedding_generator.py` | Embeds the chunks (all-MiniLM-L6-v2) into a named Chroma collection → `Datasets/rag_data/vector_store/` |
| `rag_system/class_mapper.py` | **Build-time mapping job** (expand → retrieve → verify → mitigate with a local LLM) → `artifacts/knowledge/class_profiles.json` |
| `rag_system/rag_integration.py` | Inference-time `RAGIntegrator`: serves the cached profile for a label; falls back to a name query for unknown labels; blacklists Benign |
| `rag_system/run_inference_with_rag.py` | Demo: NN inference + RAG enrichment on `Datasets/test_data.csv` |
| `rag_system/llm_client.py` | Minimal OpenAI-compatible client for local LLM servers (LM Studio); defensive JSON parsing with token-budget escalation for thinking models |

### Build

```
# 1. Knowledge base (re-run only if the source files change)
python rag_system/stix_chunker.py
python rag_system/embedding_generator.py                      # stix_knowledge_base

python rag_system/nvd_chunker.py                              # ~30 s, relevance-filtered
python rag_system/embedding_generator.py \
    --chunks Datasets/rag_data/chunks/nvd_chunks.json \
    --collection nvd_knowledge_base                           # a few minutes

# 1b. Mitigations (re-run only if the STIX bundles change)
python rag_system/mitigation_chunker.py                       # ~108 live mitigations
python rag_system/embedding_generator.py \
    --chunks Datasets/rag_data/chunks/mitigation_chunks.json \
    --collection mitigation_knowledge_base                    # seconds

# 2. Class mapping (27b thinking ~3.5 h, or 9b --no-thinking ~10 min — run in background)
lms server start
nohup python -u rag_system/class_mapper.py --model qwen/qwen3.8-27b --workers 4 \
    > mapper.log 2>&1 &

# Mitigations only — augment an existing profile (9b, ~5 min, foreground is fine):
python rag_system/class_mapper.py --mitigations-only --model qwen/qwen3.5-9b \
    --no-thinking --workers 2
```

`class_mapper.py` saves `artifacts/knowledge/class_profiles.json` incrementally
per class, so an interrupted run continues with `--resume`; `--force` re-maps
classes (including abstained ones); `--classes Slowloris` re-maps a single
class. `--workers` runs classes in parallel up to the model's batch limit
(`lms ps` → `PARALLEL`). `--mitigations-only` keeps the stored definitions
and verified references and only (re)computes the mitigation stage.

> Qwen3-series models are thinking models: the verify step spends several
> thousand reasoning tokens and can take minutes per class — the budget
> auto-escalates if a run is truncated, which is what the timings in the log
> and in each profile's `_timings` reflect. Pass `--no-thinking` on models
> that support it.

### Inference

```
python rag_system/run_inference_with_rag.py --num-samples 10
```

The demo auto-detects whether the input CSV's categorical columns hold raw
values or training-time codes (as `Datasets/test_data.csv` does); force the
choice with `--raw-inputs` / `--coded-inputs`. Raw values are mapped through
`artifacts/flow_model/category_mapping.pkl`, and rows whose values fall outside the
training vocabulary map to code 0, the unseen slot every embedding table
reserves (mirroring `run_live_flows.py`).

Each prediction shows a RAG status: **profiled** — verified reference
entries (ATT&CK techniques and/or NVD vulnerabilities) with their source
explanation, plus a Mitigations section listing the applicable ATT&CK
defensive controls; **abstained** — the attack is real but not attributable
to any entry in the knowledge base; **fallback** — label unknown to the
mapper, legacy name query against the vector store (all collections, merged).
Benign (blacklisted) predictions skip RAG.

### Abstained classes = shopping list

Abstained classes are the ones the current sources can't explain. Add source
material for them (new STIX files, NVD feed refresh, …) to the store, then
re-map with `--force`. The abstained entries still carry the LLM's definition
and nearest candidates, so they can be explained even without a verified
match.

Artifacts in `Datasets/rag_data/` (gitignored — regeneratable; the one committed
output, `class_profiles.json`, ships from `artifacts/knowledge/`):

| Path | Contents |
| --- | --- |
| `Datasets/rag_data/chunks/stix_chunks.json` | Per-technique chunks (name, description, tactics, source) |
| `Datasets/rag_data/chunks/nvd_chunks.json` | Per-CVE chunks, DoS-relevant subset of the NVD (CWE/severity/affected in content; KEV-flagged) |
| `Datasets/rag_data/chunks/mitigation_chunks.json` | Per-mitigation chunks from the STIX `course-of-action` objects |
| `Datasets/rag_data/vector_store/` | Chroma persistent database: collections `stix_knowledge_base` + `nvd_knowledge_base` + `mitigation_knowledge_base` |
| `artifacts/knowledge/class_profiles.json` | Build-time LLM mapping consumed at inference (**committed**) |

The **vector store is not committed** — it is ~430 MB of Chroma internals
(`chroma.sqlite3` alone is ~325 MB, over the per-file limit). Rebuild it from
the chunks via the steps below, or download the pre-built copy out of band
(see [External data bundle](#external-data-bundle-out-of-band)); the minimal
archive extracts it to `Datasets/rag_data/vector_store/`.

NVD raw data lives in `Datasets/nvd/` (gitignored): `cves/nvdcve-2.0-*.json`
(annual feeds from https://nvd.nist.gov/vuln/data-feeds) and `kev.json`
(CISA Known Exploited Vulnerabilities). Re-download periodically; the chunker
keeps a CVE if its CWE is in the DoS family (400/401/248/252/770/772/835) or
its description matches the attack keyword set, and flags CISA-KEV entries.

## Knowledge graph (`kg/`)

The KG lives in one database, resolved automatically: **`aci-iot-kg`** on
Neo4j when a server is reachable, otherwise the embedded Kuzu graph. It holds
two layers:

- the **static reference layer**, built from the RAG artifacts (classes,
  ATT&CK tactics, CVE–technique links, CISA KEV flags);
- the **runtime layer**: live flow rows and per-source-IP session paths
  (`:Session -[:STEP]-> :AttackClass`, `--sessions`, on by default with
  `--kg`). The console and the web console append to this layer; the
  situation panel derives recurring playbooks and novel TTPs from it, and
  clearing sessions deletes the runtime nodes while the static KG stays
  untouched.

Build or rebuild the graph with:

```
python -m kg                 # auto: Neo4j if reachable, else embedded Kuzu
python -m kg --engine kuzu   # force Kuzu (artifacts/knowledge/kg.kuzu — committed)
python -m kg --engine neo4j  # force Neo4j (creates/uses the aci-iot-kg db)
python -m kg --reset         # drop + recreate the target database first
```

The embedded Kuzu graph (`artifacts/knowledge/kg.kuzu`, 92.4 MiB) ships with the
repo, so the console and the KG queries work out of the box; re-running
`python -m kg` rebuilds it from the RAG artifacts.

It reports the backend it resolved to plus the node/edge counts. Re-running
rebuilds from the RAG artifacts; the `aci-iot` prediction graph is never
touched. The engine is **auto-selected** (Neo4j first, embedded Kuzu as the
fallback) so the same command runs on a Mac with Neo4j Desktop and in the
container with no server; force it with `--engine` or `KG_ENGINE`. If neither
backend is available the rest of the system still runs — the KG brief simply
gracefully misses.

Separately, **`aci-iot`** is an evaluation-only Neo4j database: `run_model.py`
drops and recreates it on startup and stores its sampled predictions as
`FLOW` edges (skipped cleanly when Neo4j is unreachable or `NEO4J_PASSWORD`
is unset). The live console and the web console never write to it.

## Testing, packaging & container

**Running the tests.** `make test` runs the full test suite. The tests need
no model files, no dataset, and no external services, so they pass on a
fresh clone immediately after installation. `make test-fast` is the quicker
subset; it skips the slower tests that drive a headless browser.

**Running the system in Docker.** As an alternative to the Python setup in
[Getting started](#getting-started), the project packages as a Docker
container. The image holds the code, the trained model, and the knowledge
graph, so nothing has to be downloaded; the dataset itself (~106 GB) is too
large to include, so the container reads it from your local `Datasets/`
folder and `make docker-run` shares that folder with the container
automatically.

```
make docker-build      # build the image
make docker-run        # start the dashboard (uses ./Datasets by default)
make docker-shell      # open a terminal inside the container, same folder shared
```

Two details matter before a first run. The dashboard reads
`Datasets/test_data.csv` at startup, so a container started with no data at
all exits immediately with an "input file not found" message; the minimal
archive described under [Acquiring the data](#acquiring-the-data) contains
that file and is enough to start the dashboard. And if `Datasets/` does not
exist, `make docker-run` stops with an error explaining what to do instead
of starting a container that cannot work.

Once the container starts, the dashboard is at `http://localhost:8787` and
uses the built-in knowledge graph, so no Neo4j installation is needed. The
equivalent plain-Docker command:

```
docker run -p 8787:8787 -v "$PWD/Datasets:/app/Datasets" aci-iot-id
```

On the packaging side, `pyproject.toml` defines what a pip installation
provides (the `aci-iot-id` command starts the dashboard), and a GitHub
Actions workflow checks on every push that the package installs, the test
suite passes, and the Docker image builds and starts.
