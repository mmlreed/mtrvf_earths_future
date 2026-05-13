# -*- coding: utf-8 -*-
"""
normalize_seam_rates_by_class.py

Compute normalized occurrence rates (occurrences / length) per seam bucket by merging:
  1) a counts CSV (bucket -> counts)
  2) a lengths CSV (bucket -> total length in km)

This extends the original "lengths_and_counts_hist.py" by supporting class-specific counts,
e.g. Y_G, Y_L, N_G, N_L, and emitting per-km rates for each class in the output CSV.

Inputs
------
Counts CSV:
  Must contain:
    - bucket column (default: seam_canonical)
    - class count columns (default: Y_G,Y_L,N_G,N_L)   [override with --class-cols]
  Optionally may contain:
    - a total count column (default name: count; override with --counts-count-col)
      If present, it is used as total count unless you pass --recompute-total.

Lengths CSV:
  Must contain:
    - bucket column (default: seam_canonical)
    - length column in km (default: total_length; override with --lengths-length-col)

Outputs
-------
- Merged CSV including total and per-class rates:
    seam_canonical, count, total_length_km, rate_per_km,
    <class cols...>, rate_per_km_<class>...
  plus scaled columns if --per-km-scale != 1

- Optional histogram PNG (default series: total rate_per_km; choose with --plot-series)

- Optional "orphans" CSV listing buckets present only in counts or only in lengths

USAGE
-----
python normalize_seam_rates_by_class.py \
    out_counts_by_bucket.csv \
    lengths_per_bucket.csv \
    -o seam_rates_by_class.csv \
    --class-cols "Y_G,Y_L,N_G,N_L" \
    --plot seam_rates_by_class.png \
    --plot-series total \
    --exclude "UNKNOWN,Pike_UE_ambiguous,Legacy_H1,Legacy_H2,Legacy_H3" \
    --per-km-scale 100 \
    --sort-by rate \
    --top-n 25
"""

import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np

def parse_list(s: str):
    if not s:
        return []
    return [i.strip() for i in s.split(",") if i.strip()]

def ensure_numeric(df: pd.DataFrame, cols, fill=0.0, ctx=""):
    for c in cols:
        if c not in df.columns:
            sys.exit(f"Missing required column '{c}'{(' in ' + ctx) if ctx else ''}.")
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(fill)
    return df

def main():
    ap = argparse.ArgumentParser(description="Normalize seam bucket counts by outcrop length (adds per-class rates).")
    ap.add_argument("counts_csv", type=Path, help="CSV with bucket counts (now supports Y_G/Y_L/N_G/N_L, etc.)")
    ap.add_argument("lengths_csv", type=Path, help="CSV with bucket lengths (km)")
    ap.add_argument("-o", "--out-csv", type=Path, required=True, help="Output merged CSV with normalized rates")
    ap.add_argument("--plot", type=Path, help="Optional output PNG for histogram")

    # Column names
    ap.add_argument("--counts-bucket-col", default="seam_canonical")
    ap.add_argument("--counts-count-col", default="count", help="Total count column name if present (legacy).")
    ap.add_argument("--lengths-bucket-col", default="seam_canonical")
    ap.add_argument("--lengths-length-col", default="total_length", help="Length column in km from your generator")

    # Class columns
    ap.add_argument("--class-cols", default="Y_G,Y_L,N_G,N_L",
                    help="Comma-separated class count columns in counts CSV.")
    ap.add_argument("--recompute-total", action="store_true",
                    help="If set, total 'count' is recomputed as sum(class-cols) even if counts-count-col exists.")
    ap.add_argument("--require-all-classes", action="store_true",
                    help="If set, fail if ANY class col is missing. Default is also to fail; this just makes intent explicit.")

    # Filtering & presentation
    ap.add_argument("--exclude", default="",
                    help="Comma-separated bucket names to exclude from the plot (and optionally from CSV if --drop-excluded).")
    ap.add_argument("--drop-excluded", action="store_true",
                    help="If set, excluded buckets are removed from the output CSV as well.")
    ap.add_argument("--min-length", type=float, default=0.0,
                    help="Drop rows with total_length_km <= this threshold in the plot (still written to CSV).")
    ap.add_argument("--per-km-scale", type=float, default=1.0,
                    help="Scale factor for *scaled* rate columns (e.g., 100 => per 100 km).")
    ap.add_argument("--sort-by", choices=["rate", "count", "length"], default="rate",
                    help="Sort histogram by this key.")
    ap.add_argument("--top-n", type=int, default=20, help="Top N buckets to show in the histogram.")
    ap.add_argument("--plot-series", default="total",
                    help="Which series to plot: 'total' or one of the class columns (e.g., Y_G).")

    # Diagnostics
    ap.add_argument("--orphans-out", type=Path, help="CSV to list buckets found only in counts or only in lengths.")
    args = ap.parse_args()

    class_cols = parse_list(args.class_cols)
    if not class_cols:
        sys.exit("--class-cols must list at least one class column.")

    # --- Read inputs ---
    try:
        dfC = pd.read_csv(args.counts_csv)
    except Exception as e:
        sys.exit(f"Failed reading counts CSV: {args.counts_csv}\n{e}")

    try:
        dfL = pd.read_csv(args.lengths_csv)
    except Exception as e:
        sys.exit(f"Failed reading lengths CSV: {args.lengths_csv}\n{e}")

    # --- Sanity check columns (bucket/length required) ---
    if args.counts_bucket_col not in dfC.columns:
        sys.exit(f"Counts CSV missing required bucket column '{args.counts_bucket_col}'.")
    if args.lengths_bucket_col not in dfL.columns:
        sys.exit(f"Lengths CSV missing required bucket column '{args.lengths_bucket_col}'.")
    if args.lengths_length_col not in dfL.columns:
        sys.exit(f"Lengths CSV missing required length column '{args.lengths_length_col}'.")

    # --- Build counts frame ---
    keepC = [args.counts_bucket_col] + class_cols
    # include legacy total count if present
    has_total = args.counts_count_col in dfC.columns
    if has_total:
        keepC.append(args.counts_count_col)

    dfC = dfC[keepC].copy()
    dfC = dfC.rename(columns={args.counts_bucket_col: "seam_canonical"})

    # numeric conversion for classes
    dfC = ensure_numeric(dfC, class_cols, fill=0.0, ctx="counts CSV")

    # total count logic
    if (has_total and not args.recompute_total):
        dfC[args.counts_count_col] = pd.to_numeric(dfC[args.counts_count_col], errors="coerce").fillna(0.0)
        dfC["count"] = dfC[args.counts_count_col].astype(float)
    else:
        dfC["count"] = dfC[class_cols].sum(axis=1).astype(float)

    # --- Build lengths frame ---
    dfL = dfL[[args.lengths_bucket_col, args.lengths_length_col]].copy()
    dfL = dfL.rename(columns={args.lengths_bucket_col: "seam_canonical",
                              args.lengths_length_col: "total_length_km"})
    dfL["total_length_km"] = pd.to_numeric(dfL["total_length_km"], errors="coerce").fillna(0.0).astype(float)

    # --- Merge ---
    merged = pd.merge(dfC, dfL, on="seam_canonical", how="outer", validate="one_to_one")

    # Fill NaNs after merge
    merged["count"] = merged["count"].fillna(0.0).astype(float)
    merged["total_length_km"] = merged["total_length_km"].fillna(0.0).astype(float)
    for c in class_cols:
        if c in merged.columns:
            merged[c] = merged[c].fillna(0.0).astype(float)
        else:
            # If a class column was missing in counts for a bucket created by outer merge, set to 0.
            merged[c] = 0.0

    # --- Orphans diagnostics ---
    in_counts = set(dfC["seam_canonical"])
    in_lengths = set(dfL["seam_canonical"])
    only_counts = sorted(in_counts - in_lengths)
    only_lengths = sorted(in_lengths - in_counts)

    if args.orphans_out:
        rows = ([{"seam_canonical": b, "present_in": "counts_only"} for b in only_counts] +
                [{"seam_canonical": b, "present_in": "lengths_only"} for b in only_lengths])
        pd.DataFrame(rows).to_csv(args.orphans_out, index=False)

    # --- Compute total + per-class rates ---
    length = merged["total_length_km"].values
    length_ok = length > 0

    merged["rate_per_km"] = np.where(length_ok, merged["count"].values / length, np.nan)
    if args.per_km_scale and float(args.per_km_scale) != 1.0:
        merged["rate_scaled"] = merged["rate_per_km"] * float(args.per_km_scale)

    for c in class_cols:
        rcol = f"rate_per_km_{c}"
        merged[rcol] = np.where(length_ok, merged[c].values / length, np.nan)
        if args.per_km_scale and float(args.per_km_scale) != 1.0:
            merged[f"rate_scaled_{c}"] = merged[rcol] * float(args.per_km_scale)

    # --- Optional exclusion list ---
    exclude_set = set(parse_list(args.exclude))
    if args.drop_excluded and exclude_set:
        merged_out = merged[~merged["seam_canonical"].isin(exclude_set)].copy()
    else:
        merged_out = merged.copy()

    # --- Write merged CSV ---
    out_cols = ["seam_canonical", "count"] + class_cols + ["total_length_km", "rate_per_km"]
    if args.per_km_scale and float(args.per_km_scale) != 1.0:
        out_cols.append("rate_scaled")
    out_cols += [f"rate_per_km_{c}" for c in class_cols]
    if args.per_km_scale and float(args.per_km_scale) != 1.0:
        out_cols += [f"rate_scaled_{c}" for c in class_cols]

    # Sort output by total rate desc (mirrors original behavior)
    merged_out.sort_values("rate_per_km", ascending=False).to_csv(args.out_csv, index=False, columns=out_cols)
    print(f"Wrote normalized CSV → {args.out_csv}")

    # --- Plot (optional) ---
    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plot_df = merged_out.copy()

            # Filter for plotting
            if exclude_set:
                plot_df = plot_df[~plot_df["seam_canonical"].isin(exclude_set)].copy()
            if args.min_length > 0:
                plot_df = plot_df[plot_df["total_length_km"] > float(args.min_length)].copy()

            # choose plot series
            series = args.plot_series.strip()
            if series.lower() == "total":
                base_rate = "rate_per_km"
                base_scaled = "rate_scaled" if ("rate_scaled" in plot_df.columns) else None
                base_count = "count"
            else:
                if series not in class_cols:
                    sys.exit(f"--plot-series must be 'total' or one of class-cols. Got '{series}'.")
                base_rate = f"rate_per_km_{series}"
                base_scaled = f"rate_scaled_{series}" if (f"rate_scaled_{series}" in plot_df.columns) else None
                base_count = series

            # sort key
            if args.sort_by == "rate":
                key = base_rate
                plot_df = plot_df[np.isfinite(plot_df[key])]
            elif args.sort_by == "count":
                key = base_count
            else:
                key = "total_length_km"

            plot_df = plot_df.sort_values(key, ascending=False)
            if args.top_n and args.top_n > 0:
                plot_df = plot_df.head(int(args.top_n))

            if plot_df.empty:
                print("Plot skipped: no data after filtering.")
            else:
                fig, ax = plt.subplots(figsize=(12, 6))
                ycol = base_scaled if base_scaled else base_rate
                ax.bar(plot_df["seam_canonical"], plot_df[ycol])
                ax.set_ylabel(ycol.replace("_", " "))
                ax.set_xlabel("Seam bucket")
                if base_scaled:
                    ax.set_title(f"Normalized occurrences ({series}) per {int(args.per_km_scale)} km")
                else:
                    ax.set_title(f"Normalized occurrences ({series}) per km")
                ax.set_xticklabels(plot_df["seam_canonical"], rotation=90, ha="right")
                fig.tight_layout()
                fig.savefig(args.plot, dpi=200)
                plt.close(fig)
                print(f"Wrote histogram PNG → {args.plot}")

        except Exception as e:
            print(f"(Non-fatal) Could not create plot: {e}", file=sys.stderr)

    # --- Friendly diagnostics ---
    if only_counts or only_lengths:
        print("Note: some buckets were only present in one file.")
        if only_counts:
            print(" - In counts only:", ", ".join(only_counts[:10]) + (" ..." if len(only_counts) > 10 else ""))
        if only_lengths:
            print(" - In lengths only:", ", ".join(only_lengths[:10]) + (" ..." if len(only_lengths) > 10 else ""))

if __name__ == "__main__":
    main()
