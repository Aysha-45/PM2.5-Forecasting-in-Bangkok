"""Find districts (stations) that exist in BOTH bma and openaq, matched by the
normalized station name prepare_data.py already computes. Outputs each org's
row index into that org's stations.csv / windowed N axis, so
train_fedavg_per_location.py can slice out exactly that one district.

Usage: python match_stations.py --prepared_dir ./prepared --outdir ./matched
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared_dir", default="./prepared")
    p.add_argument("--org1", default="bma")
    p.add_argument("--org2", default="openaq")
    p.add_argument("--outdir", default="./matched")
    args = p.parse_args()

    prepared_dir = Path(args.prepared_dir)
    s1 = pd.read_csv(prepared_dir / f"{args.org1}_stations.csv").reset_index()
    s2 = pd.read_csv(prepared_dir / f"{args.org2}_stations.csv").reset_index()
    s1 = s1.rename(columns={"index": "bma_index"})
    s2 = s2.rename(columns={"index": "openaq_index"})

    matched = s1[["station", "bma_index"]].merge(s2[["station", "openaq_index"]], on="station", how="inner")

    only1 = sorted(set(s1["station"]) - set(s2["station"]))
    only2 = sorted(set(s2["station"]) - set(s1["station"]))

    print(f"{args.org1}: {len(s1)} districts   {args.org2}: {len(s2)} districts")
    print(f"Matched (present in both, same physical location): {len(matched)}")
    print(f"{args.org1}-only (no cross-org partner): {len(only1)}  -> {only1}")
    print(f"{args.org2}-only (no cross-org partner): {len(only2)}  -> {only2}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    matched.to_csv(outdir / "matched_stations.csv", index=False)
    print(f"Saved -> {outdir / 'matched_stations.csv'}")


if __name__ == "__main__":
    main()
