"""Build per-flow payload features from the ACI-IoT payload CSV and join to the main CSV.

Features are aggregated per 5-tuple; flows without payload rows get zeros,
which are neutral after standardization.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))

from payload_features import (  # noqa: E402
    FLOW_PAYLOAD_COLS,
    aggregate_flow_payload_features,
    extract_payload_features,
)

DATA = ROOT / "Datasets"
PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"
MAIN_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023.csv"
OUTPUT_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-with-payload.csv"

# Payload CSV protocol names -> numeric codes in the main CSV
PROTO_MAP = {"tcp": 6, "udp": 17, "other": 0}


def extract_per_packet_features(payload_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-packet features indexed like payload_df, plus flow_id for joining."""
    n = len(payload_df)
    print(f"Extracting per-packet features from {n:,} packets...")
    t0 = time.time()

    proto_nums = payload_df["protocol_m"].map(PROTO_MAP).fillna(0).astype(int)
    flow_ids = (
        payload_df["srcip"].astype(str) + "-" +
        payload_df["dstip"].astype(str) + "-" +
        payload_df["sport"].astype(str) + "-" +
        payload_df["dsport"].astype(str) + "-" +
        proto_nums.astype(str)
    )

    chunk_size = 50_000
    all_packet_feats = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = payload_df.iloc[start:end]

        for i, row in chunk.iterrows():
            hex_str = row["payload"]
            if pd.isna(hex_str) or len(str(hex_str)) < 2:
                pb = b""
            else:
                try:
                    pb = bytes.fromhex(str(hex_str))
                except ValueError:
                    pb = b""
            feats = extract_payload_features(pb)
            all_packet_feats.append(feats)

        if (start // chunk_size) % 10 == 0:
            elapsed = time.time() - t0
            done = end
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n - done) / rate if rate > 0 else 0
            print(f"  {done:,}/{n:,} packets ({100*done/n:.0f}%) "
                  f"[{elapsed:.0f}s elapsed, {rate:.0f} pkt/s, ETA {eta:.0f}s]")

    per_packet = pd.DataFrame(all_packet_feats, index=payload_df.index)
    per_packet["flow_id"] = flow_ids

    elapsed = time.time() - t0
    print(f"Per-packet extraction done in {elapsed:.1f}s")
    return per_packet


def aggregate_to_flows(per_packet: pd.DataFrame) -> pd.DataFrame:
    """Group packet rows by flow_id into the FLOW_PAYLOAD_COLS aggregate features."""
    print(f"Aggregating {len(per_packet):,} packets into flows...")
    t0 = time.time()

    grouped = per_packet.groupby("flow_id")

    flows_df = pd.DataFrame({
        "payload_len_mean": grouped["payload_len"].mean(),
        "payload_len_max": grouped["payload_len"].max(),
        "payload_len_min": grouped["payload_len"].min(),
        "payload_len_std": grouped["payload_len"].std(ddof=0),
        "http_frac": grouped["has_http"].mean(),
        "https_frac": grouped["has_https"].mean(),
        "dns_frac": grouped["has_dns"].mean(),
        "ssh_frac": grouped["has_ssh"].mean(),
        "telnet_frac": grouped["has_telnet"].mean(),
        "smtp_frac": grouped["has_smtp"].mean(),
        "irc_frac": grouped["has_irc"].mean(),
        "entropy_mean": grouped["entropy"].mean(),
        "ascii_ratio_mean": grouped["ascii_ratio"].mean(),
        "null_ratio_mean": grouped["null_ratio"].mean(),
        "repeated_byte_ratio_mean": grouped["repeated_byte_ratio"].mean(),
    })
    # ddof=0 keeps single-packet flows at std 0 instead of NaN; fillna is a guard.
    flows_df = flows_df.fillna(0.0)
    elapsed = time.time() - t0
    print(f"Aggregation done: {len(flows_df):,} flows in {elapsed:.1f}s")
    return flows_df


def main():
    parser = argparse.ArgumentParser(
        description="Build per-flow payload features and join to the main ACI-IoT CSV"
    )
    parser.add_argument("--sample", type=int, default=0,
                        help="If >0, only process the first N packets (for testing)")
    parser.add_argument("--output", type=str, default=str(OUTPUT_CSV),
                        help="Output CSV path")
    args = parser.parse_args()

    print(f"Loading payload CSV: {PAYLOAD_CSV}")
    if args.sample > 0:
        payload_df = pd.read_csv(PAYLOAD_CSV, nrows=args.sample)
        print(f"  (sampling first {args.sample:,} rows)")
    else:
        payload_df = pd.read_csv(PAYLOAD_CSV)
    print(f"  {len(payload_df):,} packets, {payload_df['protocol_m'].value_counts().to_dict()}")

    print(f"Loading main CSV: {MAIN_CSV}")
    main_df = pd.read_csv(MAIN_CSV)
    print(f"  {len(main_df):,} flows")

    per_packet = extract_per_packet_features(payload_df)

    flows_df = aggregate_to_flows(per_packet)

    print(f"\nJoining {len(flows_df):,} payload flows to {len(main_df):,} main flows...")
    t0 = time.time()

    merged = main_df.merge(flows_df, left_on="Flow ID", right_index=True, how="left")

    # Count matches before filling NaNs; afterwards they are indistinguishable.
    n_with_payload = int(merged[FLOW_PAYLOAD_COLS[0]].notna().sum())
    n_without = len(merged) - n_with_payload
    merged[FLOW_PAYLOAD_COLS] = merged[FLOW_PAYLOAD_COLS].fillna(0.0)

    elapsed = time.time() - t0
    print(f"  Join done in {elapsed:.1f}s")
    print(f"  Flows with payload data: {n_with_payload:,} ({100*n_with_payload/len(merged):.1f}%)")
    print(f"  Flows without (zeroed):  {n_without:,} ({100*n_without/len(merged):.1f}%)")

    print(f"\nSaving to {args.output}")
    merged.to_csv(args.output, index=False)
    print(f"  {len(merged):,} rows, {merged.shape[1]} columns")
    print(f"  New payload columns: {FLOW_PAYLOAD_COLS}")

    print(f"\n=== Payload feature statistics ===")
    for col in FLOW_PAYLOAD_COLS:
        s = merged[col]
        nonzero = s.ne(0).sum()
        print(f"  {col:<30} mean={s.mean():.4f}  std={s.std():.4f}  "
              f"min={s.min():.4f}  max={s.max():.4f}  nonzero={nonzero:,}")


if __name__ == "__main__":
    main()
