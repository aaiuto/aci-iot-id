# scapy_cnn_v44_perfile — 44-feature per-file shadow model

Seed-42 per-file-labeled CNNMLP, trained in INVESTIGATION_LOG §40
as the matched-feature baseline for the 44-feature decomposition.
Same harness and hyperparameters as the §31 baseline; fragment
root `train_fragments` (per-file labels); layout
`deployed44_layout.json` — 44 numeric features, `Flow Duration`
absent. Raw macro-13 F1 on the 82,850-row holdout sample:
0.7636 (four-seed mean 0.7629 ± 0.0070).

Promoted 2026-12-24 as the GUI shadow-model default so shadow
comparisons against the served 44-feature relabeled model
differ only in labeling. `artifacts/scapy_cnn_v2/` (45-feature,
pre-cutover deployed model) is untouched and remains the
rollback artifact.
