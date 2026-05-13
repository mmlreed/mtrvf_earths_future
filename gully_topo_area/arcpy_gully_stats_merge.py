# ====================== CONFIG (EDIT THESE) ======================
points_fc   = "Z:/lidar_dod_working/kentucky/tiptop/tiptop_gullies_final.shp"
points_id   = "EID"   # integer join field on the points shapefile

# For one topographic derivative (e.g., SPI) provide the 3 phase CSVs for each stat:
# Each CSV must have columns like: id, median_10ft, median_20ft, median_25ft (order does not matter)
inputs = [
    {"phase": 1,
     "median": "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase1_drainage_area_fd_median.csv",
     "mean":   "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase1_drainage_area_fd_mean.csv",
     "max":    "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase1_drainage_area_fd_maximum.csv"},
    {"phase": 2,
     "median": "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase2_drainage_area_fd_median.csv",
     "mean":   "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase2_drainage_area_fd_mean.csv",
     "max":    "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase2_drainage_area_fd_maximum.csv"},
    {"phase": 3,
     "median": "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase3_drainage_area_fd_median.csv",
     "mean":   "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase3_drainage_area_fd_mean.csv",
     "max":    "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_phase3_drainage_area_fd_maximum.csv"},
]

# Optional prefix for output columns (use "" for none; e.g., "SPI_" if you’ll merge multiple derivatives later)
col_prefix = ""   # e.g., "SPI_"

# Final merged CSV (all point fields + all joined stats)
out_csv = "Y:/kentucky_gully_stats/tiptop/Drainage_area_fd8/tiptop_drainage_area_fd8_all_phases.csv"
# ================================================================

import arcpy, os, re
import pandas as pd
import numpy as np

arcpy.env.overwriteOutput = True
os.makedirs(os.path.dirname(out_csv), exist_ok=True)

# -------- helpers --------
def to_int_safe(x):
    if pd.isna(x): return np.nan
    try:
        return int(x)
    except Exception:
        try:
            return int(float(str(x).strip()))
        except Exception:
            return np.nan

def read_points_to_df(fc, id_field):
    fields = [f.name for f in arcpy.ListFields(fc) if f.type not in ("Geometry", "Raster")]
    arr = arcpy.da.FeatureClassToNumPyArray(fc, fields, skip_nulls=False)
    df = pd.DataFrame(arr)
    df.columns = [str(c) for c in df.columns]
    if id_field not in df.columns:
        raise RuntimeError(f"Join field '{id_field}' not found in {fc}")
    df["_join_id"] = df[id_field].apply(to_int_safe)
    return df

def read_phase_csv(csv_path, stat_key, phase, prefix=""):
    """
    Read one CSV for a stat category. Accepts multiple input labels:
      - 'median' -> matches 'median_10ft'
      - 'mean'   -> matches 'mean_10ft' or 'average_10ft'
      - 'max'    -> matches 'max_10ft' or 'maximum_10ft'
    Renames to output abbreviations: median->med, mean/average->mean, max/maximum->max
    Returns dataframe indexed by _join_id with only the renamed stat columns.
    """
    if not csv_path or not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    if "id" not in df.columns:
        raise RuntimeError(f"'id' column not found in {csv_path}")
    df["_join_id"] = df["id"].apply(to_int_safe)

    # input labels to accept per stat
    accept = {
        "median": ["median"],
        "mean":   ["mean", "average"],
        "max":    ["max", "maximum"]
    }[stat_key]

    # output abbreviation
    out_abbr = {"median": "med", "mean": "mean", "max": "max"}[stat_key]

    # build a regex that matches any accepted label
    alt = "|".join(accept)
    pattern = re.compile(rf"^(?:{alt})_(\d+)ft$", re.IGNORECASE)

    rename_map = {}
    for col in df.columns:
        m = pattern.match(col)
        if m:
            r = int(m.group(1))
            new = f"{prefix}{out_abbr}{r}_{phase}" if prefix else f"{out_abbr}{r}_{phase}"
            rename_map[col] = new

    if not rename_map:
        raise RuntimeError(f"No '{' or '.join(accept)}_<N>ft' columns found in {csv_path}")

    keep = ["_join_id"] + list(rename_map.keys())
    df = df[keep].rename(columns=rename_map)
    return df.set_index("_join_id")

def pretty_intish(series):
    if pd.api.types.is_float_dtype(series):
        return series.astype("Int64")
    return series

# -------- pipeline --------
pts_df = read_points_to_df(points_fc, points_id).set_index("_join_id")
merged = pts_df.copy()

for item in inputs:
    phase = int(item["phase"])
    for stat in ("median","mean","max"):
        path = item.get(stat)
        if not path or not os.path.exists(path):
            print(f"[skip] phase {phase} {stat}: missing {path}")
            continue
        df_stat = read_phase_csv(path, stat, phase, prefix=col_prefix)
        merged = merged.join(df_stat, how="left")

# optional tidy: fix integer-like floats in original attributes
if points_id in merged.columns and pd.api.types.is_float_dtype(merged[points_id]):
    merged[points_id] = pretty_intish(merged[points_id])

merged.to_csv(out_csv, index=False)
print("Wrote:", out_csv)
print("Columns:", list(merged.columns))
