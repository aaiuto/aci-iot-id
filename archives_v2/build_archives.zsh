#!/bin/zsh
# Build updated cs6399_minimal_datasets.tar.gz + cs6399_datasets.tar.gz
# (same filenames as the Dec 7 originals, new contents) into archives_v2/.
# Sources: the two original local tarballs + post-cutover corpora in the
# OpenCode temp checkout. Does NOT overwrite the originals.
set -euo pipefail
cd /Users/alex/ASU

BASE=/private/var/folders/p4/_kmpxdk90cg0bg6v8dqmjssh0000gn/T/opencode
OLD_MIN=/Users/alex/CS6399/cs6399_minimal_datasets.tar.gz
OLD_FULL=/Users/alex/ASU/cs6399_datasets.tar.gz
OUT=archives_v2
STAGE_MIN=$OUT/stage_minimal
STAGE_FULL=$OUT/stage_full

for f in "$OLD_MIN" "$OLD_FULL" "$BASE/pattern_train" "$BASE/pattern_holdout" \
         "$BASE/deployed44_layout.json" "$BASE/pattern_layout.json" \
         "$BASE/pcap_training_layout.json" "$BASE/trust_v44_eval/metrics.json"; do
  [[ -e "$f" ]] || { echo "MISSING SOURCE: $f"; exit 1; }
done
[[ ! -e $OUT/cs6399_minimal_datasets.tar.gz && ! -e $OUT/cs6399_datasets.tar.gz ]] \
  || { echo "Refusing: output tarball already exists in $OUT"; exit 1; }
avail_gb=$(df -g . | awk 'NR==2 {print $4}')
echo "free space: ${avail_gb}G"
[[ $avail_gb -ge 130 ]] || { echo "Need >=130G free (full extract ~90G + staging)"; exit 1; }

rm -rf "$STAGE_MIN" "$STAGE_FULL"
mkdir -p "$STAGE_MIN" "$STAGE_FULL"

echo "== [1/6] Extract old minimal =="
tar -xzf "$OLD_MIN" -C "$STAGE_MIN"
rm -rf "$STAGE_MIN/Datasets/outputs/pcap_flow_eval_official_footing"

echo "== [2/6] Add scrubbed trust_v44_eval evidence bundle to minimal =="
mkdir -p "$STAGE_MIN/Datasets/outputs/pcap_flow_eval_v44"
cp -a "$BASE/trust_v44_eval/." "$STAGE_MIN/Datasets/outputs/pcap_flow_eval_v44/"
python3 - <<'PY'
import json, pathlib
root = pathlib.Path("archives_v2/stage_minimal/Datasets/outputs/pcap_flow_eval_v44")
old = "/private/var/folders/p4/_kmpxdk90cg0bg6v8dqmjssh0000gn/T/opencode"
def scrub_str(s):
    s = s.replace(f"{old}/trust_v44_eval", "Datasets/outputs/pcap_flow_eval_v44")
    s = s.replace(old, "Datasets")
    return s
def scrub(v):
    if isinstance(v, str): return scrub_str(v)
    if isinstance(v, dict): return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list): return [scrub(x) for x in v]
    return v
for p in root.rglob("*.json"):
    p.write_text(json.dumps(scrub(json.loads(p.read_text())), indent=2))
for p in list(root.rglob("*.md")) + list(root.rglob("*.log")):
    p.write_text(scrub_str(p.read_text()))
print("scrubbed")
PY
echo "remaining /private references in evidence bundle:"
grep -r -l "/private/var" "$STAGE_MIN/Datasets/outputs/pcap_flow_eval_v44" || echo "  none"

echo "== [3/6] Extract old full =="
tar -xzf "$OLD_FULL" -C "$STAGE_FULL"

echo "== [4/6] Make full a true superset of minimal + add new corpora =="
rm -rf "$STAGE_FULL/Datasets/outputs/pcap_flow_eval_official_footing"
cp -a "$STAGE_MIN/Datasets/test_data.csv" "$STAGE_FULL/Datasets/test_data.csv" 2>/dev/null || true
cp -a "$STAGE_MIN/Datasets/real-data-idle" "$STAGE_FULL/Datasets/real-data-idle"
cp -a "$STAGE_MIN/Datasets/window_pcap_model_dst.pth" \
      "$STAGE_MIN/Datasets/window_pcap_model_dst_calibrator.pkl" "$STAGE_FULL/Datasets/"
cp -a "$STAGE_MIN/Datasets/outputs/pcap_flow_eval_v44" "$STAGE_FULL/Datasets/outputs/pcap_flow_eval_v44"
cp artifacts/test_inputs/eval_holdout_v2.json "$STAGE_FULL/Datasets/eval_holdout_v2.json"
cp "$BASE/deployed44_layout.json" "$BASE/pattern_layout.json" \
   "$BASE/pcap_training_layout.json" "$STAGE_FULL/Datasets/real-data/"
cp -a "$BASE/pattern_train" "$STAGE_FULL/Datasets/real-data/pattern_train"
cp -a "$BASE/pattern_holdout" "$STAGE_FULL/Datasets/real-data/pattern_holdout"
# vuln_synth_train = pattern_train tree (hardlinks, stored once) + 18 synthetic Recon fragments
VULN_DEST="$STAGE_FULL/Datasets/real-data/vuln_synth_train"
mkdir -p "$VULN_DEST/Datasets/real-data"
cp -al "$STAGE_FULL/Datasets/real-data/pattern_train/Datasets/real-data/window-training-payload-v2" \
       "$VULN_DEST/Datasets/real-data/window-training-payload-v2"
while IFS= read -r -d '' f; do
  rel=${f#$BASE/vuln_synth_train/}
  dest="$VULN_DEST/$rel"
  mkdir -p "$(dirname "$dest")"
  cp -a "$f" "$dest"
done < <(find "$BASE/vuln_synth_train" -type f -print0)
echo "vuln_synth_train files: $(find "$VULN_DEST" -type f | wc -l | tr -d ' ') (expect 2680)"
echo "pattern_train files: $(find "$STAGE_FULL/Datasets/real-data/pattern_train" -type f | wc -l | tr -d ' ') (expect 2644)"
echo "pattern_holdout files: $(find "$STAGE_FULL/Datasets/real-data/pattern_holdout" -type f | wc -l | tr -d ' ') (expect 455)"

echo "== [5/6] Tar minimal =="
tar -czf "$OUT/cs6399_minimal_datasets.tar.gz" -C "$STAGE_MIN" Datasets

echo "== [6/6] Tar full =="
tar -czf "$OUT/cs6399_datasets.tar.gz" -C "$STAGE_FULL" Datasets

echo "== Verify =="
for a in "$OUT/cs6399_minimal_datasets.tar.gz" "$OUT/cs6399_datasets.tar.gz"; do
  echo "-- $a"
  ls -lh "$a"
  echo "  entries: $(tar -tzf "$a" | wc -l | tr -d ' ')"
  shasum -a 256 "$a"
done
echo "--- minimal key paths ---"
tar -tzf "$OUT/cs6399_minimal_datasets.tar.gz" | grep -E "test_data.csv|vector_store/chroma|scapy_full_allw|window_pcap_model_dst|pcap_flow_eval_v44/(metrics.json|predictions.parquet)" | head -n 12
echo "--- full key paths ---"
tar -tzf "$OUT/cs6399_datasets.tar.gz" | grep -E "eval_holdout_v2.json|deployed44_layout|pattern_train/Datasets/real-data/window-training-payload-v2/flows/(DoS|Recon)/|pattern_holdout/Datasets/real-data/window-training-payload-v2/flows/DoS/|vuln_synth_train/Datasets/real-data/window-training-payload-v2/flows/Recon/synthetic_vuln_slow_000" | head -n 12
echo "--- stale evidence absent? ---"
tar -tzf "$OUT/cs6399_minimal_datasets.tar.gz" | grep -c official_footing || true
tar -tzf "$OUT/cs6399_datasets.tar.gz" | grep -c official_footing || true
echo "BUILD DONE"
