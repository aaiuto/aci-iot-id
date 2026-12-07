"""Fit a temperature calibrator for the CNN window mirror.

Same protocol as calibrate_window_mirror.py: replay the held-out eval rows
through the windower to recover raw logits, split fit/hold by pcap, then fit
constrained per-class temperatures. Payload bytes are re-derived from the
ACI-IoT payload CSV (same join as the trainer) and threaded through the
windower via the _payload column. Writes a calibrator beside the CNN mirror
checkpoint; the deployed mirror is never touched.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from calibrate_model import ece, softmax
from data_prep.routing import MirrorWindower
from data_prep.window_mirror_cnn import CNNWindowRNNMirror
from taxonomy import TAXONOMY_13
from data_prep.cnn_dataset import build_payload_dict, bytes_to_tensor
from eval_pcap_flows import _flow_ids_from_df

DATA = Path(__file__).resolve().parent / "Datasets"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL = ARTIFACTS / "flow_model" / "window_pcap_model_dst_cnn_v2.pth"
DEFAULT_PREDICTIONS = DATA / "outputs" / "pcap_flow_eval_cnn_ab" / "predictions.parquet"
DEFAULT_PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"
TEMPS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
# Coarse grid: rare classes make an unrestricted per-class fit overfit.
CLASS_TEMPS = (0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0)
MIN_TOP1 = 100  # do not fit a class with fewer raw top-1 windows


CACHE_DIR = DATA / "outputs" / "window_token_cache"


def _file_stamp(path):
    st = Path(path).stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def window_cache_path(args, seq_len):
    """Stable cache path keyed on everything the tokens depend on."""
    key = {
        "model": _file_stamp(args.model),
        "predictions": _file_stamp(args.predictions),
        "payload_csv": _file_stamp(args.payload_csv),
        "sample_packets": int(args.sample_packets or 0),
        "seq_len": int(seq_len),
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return CACHE_DIR / f"{digest[:16]}.parquet"


def save_window_cache(path, w, seq_len):
    """Persist deduped windows (raw token + payload) for the next run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pcap, window_id, dst_cohort, pos, label, stored_conf = [], [], [], [], [], []
    tok_flat, payload_flat = [], []
    for _, row in w.iterrows():
        tok = np.asarray(row["tok"], dtype=np.float32).ravel()
        payload = row["_payload"]
        arr = np.asarray(payload) if payload is not None else np.zeros(seq_len, dtype=np.uint8)
        if arr.ndim == 0:
            arr = np.zeros(seq_len, dtype=np.uint8)
        arr = arr.astype(np.uint8)
        if len(arr) >= seq_len:
            arr = arr[:seq_len]
        else:
            arr = np.pad(arr, (0, seq_len - len(arr)))
        pcap.append(str(row["pcap"]))
        window_id.append(int(row["window_id"]))
        dst_cohort.append(str(row["dst_cohort"]))
        pos.append(int(row["pos"]))
        label.append(str(row["Label"]))
        stored_conf.append(float(row["stored_conf"]))
        tok_flat.append(tok.tolist())
        payload_flat.append(arr.tolist())
    table = pa.table({
        "pcap": pcap,
        "window_id": window_id,
        "dst_cohort": dst_cohort,
        "pos": pos,
        "Label": label,
        "stored_conf": stored_conf,
        "tok": tok_flat,
        "payload": payload_flat,
    })
    pq.write_table(table, path)


def load_window_cache(path, n_buckets, n_in, seq_len):
    """Reload cached windows; None when the file is unreadable."""
    try:
        import pyarrow.parquet as pq
        df = pq.read_table(path).to_pandas()
    except Exception:
        return None
    tok = np.stack([np.array(x, dtype=np.float32).reshape(n_buckets, n_in)
                    for x in df["tok"]])
    payload = np.stack([np.array(x, dtype=np.uint8) for x in df["payload"]])
    w = pd.DataFrame({
        "pcap": df["pcap"].to_numpy(),
        "window_id": df["window_id"].to_numpy(),
        "dst_cohort": df["dst_cohort"].to_numpy(),
        "pos": df["pos"].to_numpy(),
        "Label": df["Label"].to_numpy(),
        "stored_conf": df["stored_conf"].to_numpy(),
        "tok": list(tok),
        "_payload": list(payload),
    })
    return w


def build_windows(args):
    """Return raw logits, window labels, and one row per (pcap, window, dst cohort)."""
    # Force an uncalibrated load so fitting starts from raw logits.
    model = CNNWindowRNNMirror.load(
        args.model, calibrator_path=str(args.model) + ".NO_CALIBRATOR")
    if list(model.class_names) != list(TAXONOMY_13):
        raise SystemExit(f"Model classes {model.class_names} != TAXONOMY_13")

    seq_len = model.cnn_input_len
    cache_path = window_cache_path(args, seq_len)
    cached = load_window_cache(cache_path, model.n_buckets, model.n_in, seq_len)         if cache_path.exists() else None

    if cached is not None:
        w = cached
        print(f"  [cache] {len(w):,} dst windows from {w['pcap'].nunique()} pcaps "
              f"-> {cache_path.name}")
    else:
        print(f"Loading {args.predictions} ...")
        df = pd.read_parquet(args.predictions)
        need = ["_pcap", "_t0", "_row_id", "_window_id", "Label", "Dst IP", "Src IP"]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise SystemExit(f"Predictions parquet is missing columns: {missing}")

        # Re-derive payloads (not stored in the parquet) and attach them per row.
        fids = _flow_ids_from_df(df)
        if "_payload_bytes" in df.columns:
            payload_dict = {}
            for fid, raw in zip(fids, df["_payload_bytes"].to_numpy()):
                if not raw:
                    continue
                payload_dict[fid] = bytes_to_tensor(bytes(raw), model.cnn_input_len)
            print(f"  {len(payload_dict):,} payload flows (from _payload_bytes)")
        else:
            payload_dict = build_payload_dict(
                args.payload_csv, flow_ids=list(np.unique(fids)),
                seq_len=model.cnn_input_len,
                sample_nrows=(args.sample_packets or None))
            print(f"  {len(payload_dict):,} payload flows")
        df["_payload"] = [payload_dict.get(f) for f in fids]

        windower = MirrorWindower(model)
        rows = []
        for pcap, group in df.groupby("_pcap", sort=False):
            g = group.sort_values(["_t0", "_row_id"])
            windower.reset()  # NOTE: _rng is intentionally shared (cap sampling)
            for pos, row in g.iterrows():
                win = windower.add_flow(row.to_dict())
                if win is None:  # mcast/bcast dst -> no window
                    continue
                tok = windower._last_token
                if tok is None:
                    continue
                rows.append({
                    "pcap": pcap,
                    "window_id": int(row["_window_id"]),
                    "dst_cohort": win["group"]["key"],
                    "pos": int(pos),
                    "Label": row["Label"],
                    "tok": tok,
                    "_payload": row["_payload"],
                    "stored_conf": float(win["conf"]),
                })

        w = (pd.DataFrame(rows)
             .sort_values(["pcap", "window_id", "dst_cohort", "pos"])
             .drop_duplicates(["pcap", "window_id", "dst_cohort"], keep="last")
             .reset_index(drop=True))
        print(f"  {len(w):,} dst windows from {w['pcap'].nunique()} pcaps")
        save_window_cache(cache_path, w, seq_len)
        print(f"  [cache] saved -> {cache_path.name}")

    z_parts = []
    for start in range(0, len(w), 2048):
        batch = pd.DataFrame({
            "tok": list(w["tok"].iloc[start:start + 2048]),
            "_payload": list(w["_payload"].iloc[start:start + 2048]),
        })
        z_parts.append(model.predict_logits(batch))
    z = np.concatenate(z_parts).astype(np.float64)

    # Verify the replayed tokens reproduce the evaluator's stored confidence.
    p = softmax(z, 1.0)
    err = np.abs(p.max(axis=1) - w["stored_conf"].to_numpy())
    print(f"  replay check: max |Δconf| = {err.max():.2e} "
          f"(mean {err.mean():.2e})")
    if err.max() > 1e-4:
        raise SystemExit("Token replay did not reproduce stored mirror_conf; "
                         "refusing to fit a calibrator on wrong tokens.")

    y = pd.Categorical(w["Label"], categories=model.class_names).codes
    ok = y >= 0
    return z[ok], y[ok], w.loc[ok].reset_index(drop=True)


def fit_constrained(z, y, base_t, n_bins=15, passes=5):
    """Temperatures that improve ECE without changing the fit argmax."""
    t = np.full(z.shape[1], float(base_t), dtype=np.float64)
    raw_pred = z.argmax(axis=1)
    counts = np.bincount(raw_pred, minlength=z.shape[1])
    base_acc = float((softmax(z, base_t).argmax(axis=1) == y).mean())

    def score(vec):
        p = softmax(z, vec)
        return ece(y, p, n_bins), float((p.argmax(axis=1) == y).mean())

    for _ in range(passes):
        changed = False
        for c in range(z.shape[1]):
            if counts[c] < MIN_TOP1:
                continue
            cur = t[c]
            best_e, _ = score(t)
            best_t = cur
            for cand in CLASS_TEMPS:
                t[c] = cand
                e, acc = score(t)
                if acc < base_acc - 1e-9:
                    continue
                if e < best_e - 1e-9:
                    best_e, best_t = e, cand
            t[c] = best_t
            changed |= best_t != cur
        if not changed:
            break
    return t, base_acc


def evaluate(name, z, y, t, bins):
    probs = softmax(z, t)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    print(f"  {name:<24} acc {float((pred == y).mean()):7.3%}   "
          f"ECE {ece(y, probs, bins):7.4f}   "
          f"mean conf {conf.mean():7.4f}   "
          f"share>=0.85 {float((conf >= 0.85).mean()):6.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    p.add_argument("--payload-csv", type=Path, default=DEFAULT_PAYLOAD_CSV)
    p.add_argument("--sample-packets", type=int, default=0)
    p.add_argument("--out", type=Path, default=None,
                   help="default: <model stem>_calibrator.pkl")
    p.add_argument("--fit-fraction", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bins", type=int, default=15)
    args = p.parse_args()
    args.out = args.out or args.model.with_name(
        args.model.stem + "_calibrator.pkl")
    if not args.predictions.exists():
        raise SystemExit(f"Missing held-out predictions: {args.predictions}\n"
                         "Run eval_pcap_flows.py evaluate first.")

    z, y, w = build_windows(args)

    # Split by pcap so no capture appears in both slices.
    pcaps = np.array(sorted(w["pcap"].unique()), dtype=object)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(pcaps)
    cut = max(1, int(len(pcaps) * args.fit_fraction))
    fit_pcaps, hold_pcaps = set(pcaps[:cut]), set(pcaps[cut:])
    fit = w["pcap"].isin(fit_pcaps).to_numpy()
    hold = w["pcap"].isin(hold_pcaps).to_numpy()
    fit_z, fit_y = z[fit], y[fit]
    hold_z, hold_y = z[hold], y[hold]
    print(f"\nPcap-level split: fit {fit.sum():,} windows / {len(fit_pcaps)} pcaps; "
          f"hold {hold.sum():,} windows / {len(hold_pcaps)} pcaps")

    print("\nGrid-search on fit slice (ECE of top-1):")
    best_t, best_e = 1.0, None
    for t in TEMPS:
        e = ece(fit_y, softmax(fit_z, t), args.bins)
        if best_e is None or e < best_e:
            best_t, best_e = t, e
        print(f"  T={t:5.2f}  ECE={e:7.4f}")
    per_class, fit_acc = fit_constrained(fit_z, fit_y, best_t, n_bins=args.bins)
    print(f"\nGlobal best T = {best_t:g}; constrained per-class fit "
          f"(fit argmax acc held at {fit_acc:.3%})")
    for i, name in enumerate(TAXONOMY_13):
        n_top = int((fit_z.argmax(axis=1) == i).sum())
        print(f"  {name:22s} {per_class[i]:5.2f}   (fit top-1 rows: {n_top:,})")

    print("\nHeld-out evaluation (pcap-disjoint; numbers to trust):")
    evaluate("raw softmax", hold_z, hold_y, 1.0, args.bins)
    evaluate("global fitted T", hold_z, hold_y, best_t, args.bins)
    evaluate("constrained per-class", hold_z, hold_y, per_class, args.bins)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "temperature",
        # Scalar for older readers; the vector drives matching-length models.
        "temperature": float(best_t),
        "temperatures": per_class.tolist(),
        "temperature_classes": list(TAXONOMY_13),
        "fit_method": "constrained-per-class",
        "min_top1": MIN_TOP1,
        "source": str(args.predictions),
        "fit_windows": int(fit.sum()),
        "hold_windows": int(hold.sum()),
        "fit_pcaps": len(fit_pcaps),
        "hold_pcaps": len(hold_pcaps),
        "seed": args.seed,
        "bins": args.bins,
    }, args.out)
    print(f"\nSaved CNN window-mirror calibrator -> {args.out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
