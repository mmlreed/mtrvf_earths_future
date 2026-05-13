# ====================== CONFIG ======================
points_fc   = r"Z:\lidar_dod_working\kentucky\napier\napier_gullies_final.shp"
points_id   = "EID"   # integer join field on points shapefile

# One CSV per phase from your along-flow script outputs.
# Each CSV should contain at least: id, slope_mean, slope_median
inputs = [
    {"phase": 1, "csv": r"Y:\kentucky_gully_stats\napier\Slope_along_flow\phase1_alongflow_slope.csv"},
    {"phase": 2, "csv": r"Y:\kentucky_gully_stats\napier\Slope_along_flow\phase2_alongflow_slope.csv"},
    # {"phase": 3, "csv": r"Y:\kentucky_gully_stats\napier\Slope_along_flow\phase3_alongflow_slope.csv"},
]

# Input column names in each phase CSV
slope_mean_col   = "slope_mean"
slope_median_col = "slope_median"

# Optional output prefix (use "" for none; e.g., "slp_")
# If col_prefix="" -> output columns: mean_1, med_1, mean_2, med_2, ...
# If col_prefix="slp_" -> slp_mean_1, slp_med_1, ...
col_prefix = ""

# Final merged CSV (all point fields + phase slope mean/median)
out_csv = r"Y:\kentucky_gully_stats\napier\Slope_along_flow\napier_slope_all_phases.csv"
# ================================================================

import os
import arcpy
import pandas as pd
import numpy as np

arcpy.env.overwriteOutput = True
os.makedirs(os.path.dirname(out_csv), exist_ok=True)

# ---------------------- helpers ----------------------
def to_int_safe(x):
    if pd.isna(x):
        return np.nan
    try:
        return int(x)
    except Exception:
        try:
            return int(float(str(x).strip()))
        except Exception:
            return np.nan

def read_points_to_df(fc, id_field):
    """
    Read all non-geometry/non-raster fields from the points FC.
    Keeps all gully attributes (Gully_Type, DoD, etc.) exactly as requested.
    """
    fields = [f.name for f in arcpy.ListFields(fc) if f.type not in ("Geometry", "Raster")]
    arr = arcpy.da.FeatureClassToNumPyArray(fc, fields, skip_nulls=False)
    df = pd.DataFrame(arr)
    df.columns = [str(c) for c in df.columns]

    if id_field not in df.columns:
        raise RuntimeError(f"Join field '{id_field}' not found in {fc}")

    df["_join_id"] = df[id_field].apply(to_int_safe)
    if df["_join_id"].isna().all():
        raise RuntimeError(f"All values in join field '{id_field}' failed integer coercion.")

    return df

def phase_mask_from_epoch(series, phase_num):
    """
    Optional helper if a CSV includes mixed phases in one file.
    Accepts values like: 1, '1', 'phase1', 'Phase1', etc.
    """
    vals = series.astype(str).str.strip().str.lower()
    targets = {str(int(phase_num)), f"phase{int(phase_num)}"}
    return vals.isin(targets)

def dedupe_best_per_id(df, mean_col, med_col):
    """
    If duplicate IDs exist in a phase CSV, keep the 'best' row:
      1) highest count of non-null slope fields
      2) preferred status (ok > elev_adjusted > others), if status exists
      3) first occurrence
    """
    if df["_join_id"].is_unique:
        return df

    tmp = df.copy()
    tmp["_nn"] = tmp[[mean_col, med_col]].notna().sum(axis=1)

    if "status" in tmp.columns:
        status_rank = {
            "ok": 3,
            "elev_adjusted": 2,
            "short_path": 1,
        }
        s = tmp["status"].fillna("").astype(str).str.lower()
        # any status containing "ok" gets high priority
        tmp["_srank"] = np.where(s.str.contains("ok"), 3, s.map(status_rank).fillna(0)).astype(int)
    else:
        tmp["_srank"] = 0

    tmp = tmp.sort_values(by=["_join_id", "_nn", "_srank"], ascending=[True, False, False])
    tmp = tmp.drop_duplicates(subset=["_join_id"], keep="first")
    return tmp.drop(columns=["_nn", "_srank"], errors="ignore")

def read_phase_slope_csv(csv_path, phase, mean_col, med_col, prefix=""):
    """
    Read one phase CSV, keep only ID + slope_mean + slope_median,
    and rename to phase-specific output columns.
    """
    if not csv_path or not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)

    # Required columns
    if "id" not in df.columns:
        raise RuntimeError(f"'id' column not found in {csv_path}")
    if mean_col not in df.columns:
        raise RuntimeError(f"'{mean_col}' column not found in {csv_path}")
    if med_col not in df.columns:
        raise RuntimeError(f"'{med_col}' column not found in {csv_path}")

    # Optional phase filter if CSV includes epoch field
    if "epoch" in df.columns:
        m = phase_mask_from_epoch(df["epoch"], phase)
        if m.any():
            df = df[m].copy()

    df["_join_id"] = df["id"].apply(to_int_safe)
    df[mean_col] = pd.to_numeric(df[mean_col], errors="coerce")
    df[med_col]  = pd.to_numeric(df[med_col], errors="coerce")

    # Keep best row per id if duplicates exist
    df = dedupe_best_per_id(df, mean_col, med_col)

    # Output names
    out_mean = f"{prefix}mean_{phase}" if prefix else f"mean_{phase}"
    out_med  = f"{prefix}med_{phase}"  if prefix else f"med_{phase}"

    out = df[["_join_id", mean_col, med_col]].rename(
        columns={mean_col: out_mean, med_col: out_med}
    )

    return out.set_index("_join_id")

def pretty_intish(series):
    if pd.api.types.is_float_dtype(series):
        return series.astype("Int64")
    return series

# ---------------------- pipeline ----------------------
pts_df = read_points_to_df(points_fc, points_id).set_index("_join_id")
merged = pts_df.copy()

# Track phase columns order for clean output ordering
phase_cols_order = []

for item in inputs:
    phase = int(item["phase"])
    csv_path = item.get("csv", "")

    if not csv_path or not os.path.exists(csv_path):
        print(f"[skip] phase {phase}: missing CSV -> {csv_path}")
        continue

    df_phase = read_phase_slope_csv(
        csv_path=csv_path,
        phase=phase,
        mean_col=slope_mean_col,
        med_col=slope_median_col,
        prefix=col_prefix
    )

    if df_phase is None:
        print(f"[skip] phase {phase}: no data")
        continue

    merged = merged.join(df_phase, how="left")

    mean_name = f"{col_prefix}mean_{phase}" if col_prefix else f"mean_{phase}"
    med_name  = f"{col_prefix}med_{phase}"  if col_prefix else f"med_{phase}"
    for c in (mean_name, med_name):
        if c in merged.columns:
            phase_cols_order.append(c)

    # diagnostics
    n_rows = len(df_phase)
    n_match_mean = int(merged[mean_name].notna().sum()) if mean_name in merged.columns else 0
    n_match_med  = int(merged[med_name].notna().sum())  if med_name in merged.columns else 0
    print(f"[phase {phase}] rows_in_csv={n_rows}, matched_mean={n_match_mean}, matched_med={n_match_med}")

# Optional tidy: fix integer-like join field if float
if points_id in merged.columns and pd.api.types.is_float_dtype(merged[points_id]):
    merged[points_id] = pretty_intish(merged[points_id])

# Output order: original point fields first, then phase cols
orig_cols = [c for c in pts_df.columns if c in merged.columns]
phase_cols_order = [c for c in phase_cols_order if c in merged.columns]
final_cols = orig_cols + [c for c in phase_cols_order if c not in orig_cols]

# Keep any extra columns (if present) at end
extras = [c for c in merged.columns if c not in final_cols]
final_cols.extend(extras)

merged.reset_index(drop=True)[final_cols].to_csv(out_csv, index=False)

print("Wrote:", out_csv)
print("Total rows:", len(merged))
print("Output columns:")
print(final_cols)
