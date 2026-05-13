# -*- coding: utf-8 -*-
"""
--------------------------------------------------------------------

Per-class rate (mm/kyr) = 1e6 * (Σ V_m3) / ( Σ_over_tiles[ A_valid_m2(class∩AOI∩tile∩DoD) * years_tile ] )

What this script does
---------------------
1) Builds masks (OnMine / OffLarge / OffHill) clipped to AOI:
   - OnMine  = AOI ∩ MINES
   - OffLarge= (AOI ∩ RIVER) \ OnMine
   - OffHill = AOI \ Dissolve( OnMine ∪ OffLarge )
   (Merge→Dissolve methods used for unioning, like your working script)

2) Exposure areas use a DoD-valid raster mask:
   - Create 0/1 raster: valid = ~IsNull(DoD)
   - For each class, intersect with tiles to get (class∩tile) polygons,
     then ZonalStatistics SUM(valid) per polygon to count valid cells
     → area_valid_m2 = SUM * cell_area_m2
   - Summations:
       A_class_valid_m2 = Σ_over_tiles area_valid_m2
       W_class          = Σ_over_tiles (area_valid_m2 * years_tile)

3) Volumes by class (Ero_m3/Dep_m3) via clump centroid class.

Inputs
------
- AOI_FC, MINES_FC, RIVER_FC: polygons
- DOD_RASTER: DoD raster (meters); valid cells are NOT NoData
- TILES_FC with YEAR1_FIELD (earlier) and YEAR2_FIELD (later)
- CLUMPS_FC with erosion/deposition volume fields

Outputs
-------
- OUT_SUMMARY_CSV (per-class + ALL)
- OUT_DETAIL_CSV  (optional, per tile × class area & area×years)

Requires Spatial Analyst.
"""

import os, csv, math, traceback
import arcpy
from arcpy.sa import Raster, Con, IsNull, ZonalStatisticsAsTable
from datetime import datetime, date

arcpy.env.overwriteOutput = True

# ------------------------------ CONFIG ---------------------------------------

# AOI + masks
AOI_FC   = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_split_30_columns.shp"
MINES_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_mines_pericak_30_columns_with_adds_buffer_100m_erased.shp"
RIVER_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_NHDPlus_flowlines_4th_order_buffer_50m_30_columns.shp"

# DoD raster (values in meters; NoData = invalid)
DOD_RASTER = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase2_1_diff.tif"

# Tiles (used ONLY for YEAR weighting)
TILES_FC        = r"Z:\lidar_dod_working\kentucky\Ky_DEM_Data_Tiles\Ky_DEM_Data_Tiles.shp"
TILE_ID_FIELD   = "TileName"
YEAR1_FIELD     = "Phase1_Yea"   # earlier acquisition (int year or date)
YEAR2_FIELD     = "Phase2_Yea"   # later  acquisition (int year or date)

# Clumps with volumes (polygons)
CLUMPS_FC           = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy.gdb\clumps_stats_enriched"
EROSION_M3_FIELD    = "Ero_m3"
DEPOSITION_M3_FIELD = "Dep_m3"

# Outputs
OUT_GDB        = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy.gdb"
OUT_SUMMARY_CSV= r"Z:\lidar_dod_working\kentucky\rowdy\erosion_rates_summary.csv"
OUT_DETAIL_CSV = r""  # e.g., r"Z:\lidar_dod_working\kentucky\rowdy\rates_detail_by_tile.csv" or "" to skip

# -----------------------------------------------------------------------------


# ------------------------------ helpers --------------------------------------
def log(msg):
    try: arcpy.AddMessage(msg)
    except Exception: pass
    try: print(msg, flush=True)
    except Exception: pass

def ensure_gdb(gdb_path):
    folder = os.path.dirname(gdb_path)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    if not arcpy.Exists(gdb_path):
        name = os.path.splitext(os.path.basename(gdb_path))[0]
        arcpy.management.CreateFileGDB(folder or os.getcwd(), name)

def ensure_scratch_gdb():
    gdb = arcpy.env.scratchGDB
    if not gdb or not arcpy.Exists(gdb):
        base = arcpy.env.scratchFolder or os.environ.get("TEMP", os.getcwd())
        gdb = os.path.join(base, "scratch.gdb")
        if not arcpy.Exists(gdb):
            arcpy.management.CreateFileGDB(base, "scratch.gdb")
        arcpy.env.scratchGDB = gdb
    return gdb

def scratch(name_base):
    ws = ensure_scratch_gdb()
    safe = os.path.basename(str(name_base)).replace("\\","_").replace("/","_")
    return arcpy.CreateUniqueName(safe, ws)

def meters_per_unit(spref):
    try:
        v = float(getattr(spref, "metersPerUnit", 1.0))
        return v if v > 0 else 1.0
    except Exception:
        return 1.0

def dissolve_fc(in_fc, out_name):
    out_fc = scratch(out_name)
    arcpy.management.Dissolve(in_fc, out_fc)
    return out_fc

def build_masks(aoi_fc, mines_fc, river_fc, out_gdb, prefix):
    """Return OnMine, OffLarge, OffHill masks, all clipped to AOI (like your working script)."""
    ensure_gdb(out_gdb)
    onmine = os.path.join(out_gdb, f"{prefix}_onmine")
    offlr  = os.path.join(out_gdb, f"{prefix}_offlarge")
    offhl  = os.path.join(out_gdb, f"{prefix}_offhill")
    for p in (onmine, offlr, offhl):
        if arcpy.Exists(p): arcpy.management.Delete(p)

    # OnMine = AOI ∩ MINES
    arcpy.analysis.Intersect([aoi_fc, mines_fc], onmine, "ALL")

    # OffLarge = (AOI ∩ RIVER) \ OnMine  (then dissolve single-part)
    riv_aoi   = scratch(f"{prefix}_riv_aoi")
    offlr_tmp = scratch(f"{prefix}_offlarge_tmp")
    arcpy.analysis.Intersect([aoi_fc, river_fc], riv_aoi, "ALL")
    arcpy.analysis.Erase(riv_aoi, onmine, offlr_tmp)
    arcpy.management.Dissolve(offlr_tmp, offlr, multi_part="SINGLE_PART")

    # OffHill = AOI \ (OnMine ∪ OffLarge)  (MERGE→DISSOLVE for union)
    merge_ml  = scratch(f"{prefix}_mine_large_merge")
    union_ml  = scratch(f"{prefix}_mine_large_union")
    offhl_tmp = scratch(f"{prefix}_offhill_tmp")
    arcpy.management.Merge([onmine, offlr], merge_ml)
    arcpy.management.Dissolve(merge_ml, union_ml, multi_part="SINGLE_PART")
    arcpy.analysis.Erase(aoi_fc, union_ml, offhl_tmp)
    arcpy.management.Dissolve(offhl_tmp, offhl, multi_part="SINGLE_PART")

    return onmine, offlr, offhl

def valid_mask_and_cell_area(dod_path):
    """Return (valid_raster_0_1, cell_area_m2)."""
    valid = Con(IsNull(Raster(dod_path)), 0, 1)
    csx = float(arcpy.management.GetRasterProperties(dod_path, "CELLSIZEX").getOutput(0))
    csy = float(arcpy.management.GetRasterProperties(dod_path, "CELLSIZEY").getOutput(0))
    r_mpu = meters_per_unit(arcpy.Describe(dod_path).spatialReference)
    cell_area_m2 = (csx * r_mpu) * (csy * r_mpu)
    return valid, cell_area_m2

def years_between(v1, v2):
    def _to_year_number(v):
        try:
            if isinstance(v, (int, float)) and v > 0: return float(v)
            if isinstance(v, str) and v.strip().isdigit(): return float(v.strip())
        except Exception: pass
        return None
    def _to_datetime(v):
        if isinstance(v, datetime): return v
        if isinstance(v, date):     return datetime(v.year, v.month, v.day)
        if isinstance(v, str):
            s = v.strip()
            for fmt in ("%Y-%m-%d","%m/%d/%Y","%Y/%m/%d","%d-%b-%Y","%d/%m/%Y","%Y"):
                try: return datetime.strptime(s, fmt)
                except Exception: pass
        return None

    y1 = _to_year_number(v1); y2 = _to_year_number(v2)
    if y1 is not None and y2 is not None:
        return max(0.0, y2 - y1)
    d1 = _to_datetime(v1); d2 = _to_datetime(v2)
    if d1 and d2:
        return max(0.0, (d2 - d1).days / 365.2425)
    if y1 is not None and d2:
        return max(0.0, d2.year - y1)
    if d1 and y2 is not None:
        return max(0.0, y2 - d1.year)
    try:
        return max(0.0, float(v2) - float(v1))
    except Exception:
        return 0.0

def years_by_tile_dict(tiles_fc, tid_field, y1_field, y2_field):
    d = {}
    with arcpy.da.SearchCursor(tiles_fc, [tid_field, y1_field, y2_field]) as cur:
        for tid, v1, v2 in cur:
            if tid is None or v1 in (None,"") or v2 in (None,""): continue
            yrs = years_between(v1, v2)
            if yrs > 0:
                d[str(tid).strip()] = float(yrs)
    return d

def area_by_tile_valid_m2(class_fc, tiles_fc, tile_id_field, valid_ras, cell_area_m2):
    """
    For a class polygon, compute per-tile area in *valid DoD cells*:
      1) inter = Intersect([class_fc, tiles_fc])
      2) ZonalStatisticsAsTable(inter, OID, valid_ras) → SUM(valid)
      3) area_valid_m2 = SUM * cell_area_m2
    Returns dict tile_id -> area_m2, and the grand total area (m²).
    """
    inter_fc = scratch("class_x_tiles")
    arcpy.analysis.Intersect([class_fc, tiles_fc], inter_fc, "ALL")

    # build OID->tile_id map
    oid_field = arcpy.Describe(inter_fc).OIDFieldName
    oid_to_tid = {}
    with arcpy.da.SearchCursor(inter_fc, [oid_field, tile_id_field]) as cur:
        for oid, tid in cur:
            if tid is None: continue
            oid_to_tid[int(oid)] = str(tid).strip()

    # Zonal stats SUM(valid) by OID
    ztab = scratch("zs_by_oid")
    if arcpy.Exists(ztab): arcpy.management.Delete(ztab)
    ZonalStatisticsAsTable(inter_fc, oid_field, valid_ras, ztab, "DATA", "SUM")

    per_tile = {}
    total = 0.0
    with arcpy.da.SearchCursor(ztab, [oid_field, "SUM"]) as cur:
        for oid, s in cur:
            if s in (None, 0): continue
            tid = oid_to_tid.get(int(oid))
            if not tid: continue
            a = float(s) * float(cell_area_m2)
            per_tile[tid] = per_tile.get(tid, 0.0) + a
            total += a
    return per_tile, total

def unified_classes_for_join(onmine_fc, offlarge_fc, offhill_fc, aoi_fc):
    """Clip masks to AOI (already are) and merge with a class label for centroid join."""
    parts = []
    for name, fc in [("OnMine", onmine_fc), ("OffLarge", offlarge_fc), ("OffHill", offhill_fc)]:
        if not fc: continue
        c = scratch(f"{name}_clip")
        try:
            arcpy.analysis.Intersect([fc, aoi_fc], c, "ALL")
        except Exception:
            arcpy.analysis.Clip(fc, aoi_fc, c)
        if int(arcpy.management.GetCount(c)[0]) == 0:
            continue
        if "class_lbl" not in [f.name for f in arcpy.ListFields(c)]:
            arcpy.management.AddField(c, "class_lbl", "TEXT", field_length=16)
        arcpy.management.CalculateField(c, "class_lbl", f'"{name}"', "PYTHON3")
        parts.append(c)
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    out = scratch("classes_unified")
    arcpy.management.Merge(parts, out)
    return out

def clump_volumes_by_class(clumps_fc, unified_classes_fc, ero_field, dep_field):
    """Assign clump centroids to class and sum volumes by class."""
    cents = scratch("clump_centroids")
    arcpy.management.FeatureToPoint(clumps_fc, cents, "INSIDE")
    joined = scratch("cent_with_class")
    arcpy.analysis.SpatialJoin(
        cents, unified_classes_fc, joined,
        join_operation="JOIN_ONE_TO_ONE",
        join_type="KEEP_COMMON",
        match_option="HAVE_THEIR_CENTER_IN"
    )
    sums = {}
    with arcpy.da.SearchCursor(joined, ["class_lbl", ero_field, dep_field]) as cur:
        for lbl, e, d in cur:
            if not lbl: continue
            g = sums.setdefault(lbl, {"E":0.0, "D":0.0, "NC":0})
            g["E"] += float(e or 0.0)
            g["D"] += float(d or 0.0)
            g["NC"] += 1
    return sums


# ------------------------------ main -----------------------------------------
def main():
    # Spatial Analyst for Con/IsNull/ZonalStatistics
    if arcpy.CheckExtension("Spatial") != "Available":
        raise RuntimeError("Spatial Analyst license not available.")
    arcpy.CheckOutExtension("Spatial")

    # Align processing to DoD
    arcpy.env.snapRaster = DOD_RASTER
    arcpy.env.cellSize   = DOD_RASTER
    arcpy.env.extent     = DOD_RASTER
    arcpy.env.mask       = DOD_RASTER

    # Dissolve AOI
    AOI = dissolve_fc(AOI_FC, "aoi")

    # Build masks exactly like the working script
    onmine_fc, offlarge_fc, offhill_fc = build_masks(AOI, MINES_FC, RIVER_FC, OUT_GDB, "rates")

    # Validity raster & cell area
    valid_ras, cell_area_m2 = valid_mask_and_cell_area(DOD_RASTER)

    # Years per tile
    Y = years_by_tile_dict(TILES_FC, TILE_ID_FIELD, YEAR1_FIELD, YEAR2_FIELD)

    # Per-class exposure (DoD-masked) and time-weight denominators
    A_valid = {}   # class -> m²
    W = {}         # class -> m²·yr
    detail_rows = []

    for name, fc in [("OnMine", onmine_fc), ("OffLarge", offlarge_fc), ("OffHill", offhill_fc)]:
        per_tile_area, total_area = area_by_tile_valid_m2(fc, TILES_FC, TILE_ID_FIELD, valid_ras, cell_area_m2)
        A_valid[name] = total_area
        w = 0.0
        for tid, a_m2 in per_tile_area.items():
            yrs = float(Y.get(tid, 0.0))
            at = a_m2 * yrs
            w += at
            if OUT_DETAIL_CSV:
                detail_rows.append([tid, name, yrs, a_m2, at])
        W[name] = w

    # Volumes by class from clump centroids
    unified = unified_classes_for_join(onmine_fc, offlarge_fc, offhill_fc, AOI)
    vols = clump_volumes_by_class(CLUMPS_FC, unified, EROSION_M3_FIELD, DEPOSITION_M3_FIELD)

    # Build summary rows
    classes = ["OnMine", "OffLarge", "OffHill"]
    header = ["class","sum_exposure_area_km2","weighted_mean_years","sum_area_time_m2yr",
              "sum_erosion_m3","sum_deposition_m3","rate_erosion_mm_kyr","rate_deposition_mm_kyr",
              "n_clumps"]
    rows = []
    for name in classes + ["ALL"]:
        if name == "ALL":
            A = sum(A_valid.get(k,0.0) for k in classes)
            w = sum(W.get(k,0.0) for k in classes)
            E = sum(vols.get(k,{"E":0}).get("E",0.0) for k in classes)
            D = sum(vols.get(k,{"D":0}).get("D",0.0) for k in classes)
            NC= sum(vols.get(k,{"NC":0}).get("NC",0) for k in classes)
        else:
            A = A_valid.get(name, 0.0)
            w = W.get(name, 0.0)
            v = vols.get(name, {"E":0.0, "D":0.0, "NC":0})
            E, D, NC = v["E"], v["D"], v["NC"]

        wmean_years = (w / A) if A > 0 else 0.0
        rate_e = (1e6 * E / w) if w > 0 else 0.0
        rate_d = (1e6 * D / w) if w > 0 else 0.0

        rows.append([
            name,
            f"{A/1e6:.6f}",
            f"{wmean_years:.6f}",
            f"{w:.6f}",
            f"{E:.6f}",
            f"{D:.6f}",
            f"{rate_e:.6f}",
            f"{rate_d:.6f}",
            NC
        ])

    # Write outputs
    out_dir = os.path.dirname(OUT_SUMMARY_CSV) or os.getcwd()
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(OUT_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f); wcsv.writerow(header); wcsv.writerows(rows)
    log("Wrote: " + OUT_SUMMARY_CSV)
    
    # run error analysis
    records_by_class = clump_records_by_class(CLUMPS_FC, unified, EROSION_M3_FIELD, DEPOSITION_M3_FIELD)
    run_bootstrap_uncertainty(records_by_class, W, OUT_SUMMARY_CSV, classes)


    if OUT_DETAIL_CSV:
        with open(OUT_DETAIL_CSV, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["tile_id","class","years","area_valid_m2","area_time_m2yr"])
            wcsv.writerows(detail_rows)
        log("Wrote: " + OUT_DETAIL_CSV)





# ===================== UNCERTAINTY + VIZ ADD-ON (BOOTSTRAP) =====================
#   - classes (["OnMine","OffLarge","OffHill"])
#   - unified (class polygons merged with "class_lbl")
#   - CLUMPS_FC, EROSION_M3_FIELD, DEPOSITION_M3_FIELD
#   - W (per-class m²·yr denominators), OUT_SUMMARY_CSV
# and ArcGIS already imported above. Uses numpy + matplotlib (Agg backend).

import math
import numpy as _np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt

# ------------------------------- CONFIG ---------------------------------------
UNCERTAINTY = {
    # Number of bootstrap replicates
    "n_boot": 5000,
    "random_seed": 42,

    # Measurement error model (per clump volume):
    # multiplicative lognormal noise with mean 1 (mu = -0.5*sigma^2), where
    # sigma = sqrt(log(1 + rel_sd^2)); set rel_sd = 0 to disable.
    "meas_error": {
        "erosion_rel_sd": 0.10,     # 10% SD on each clump's Ero_m3
        "deposition_rel_sd": 0.10,  # 10% SD on each clump's Dep_m3
    },

    # Misclassification model:
    # If "matrix" is None, use a symmetric model where each clump is
    # reassigned to one of the OTHER two classes with total probability p.
    # Otherwise, provide a 3x3 row-stochastic confusion matrix (observed→true).
    "misclass": {
        "mode": "symmetric",  # "symmetric" or "matrix"
        "p": 0.03,            # 3% of clumps mis-assigned (split evenly to other classes)
        "matrix": None,       # e.g., [[0.96,0.02,0.02],[0.02,0.96,0.02],[0.03,0.02,0.95]]
    },

    # Plots: set to False to skip
    "make_plots": True
}
# ------------------------------------------------------------------------------


def clump_records_by_class(clumps_fc, unified_classes_fc, ero_field, dep_field):
    """
    Returns: dict { class_name: list of (ero_m3, dep_m3) } using centroid-in-class.
    This performs a SpatialJoin similarly to clump_volumes_by_class(), but keeps per-clump records.
    """
    cents = scratch("clump_centroids_recs")
    arcpy.management.FeatureToPoint(clumps_fc, cents, "INSIDE")
    joined = scratch("cent_with_class_recs")
    arcpy.analysis.SpatialJoin(
        cents, unified_classes_fc, joined,
        join_operation="JOIN_ONE_TO_ONE",
        join_type="KEEP_COMMON",
        match_option="HAVE_THEIR_CENTER_IN"
    )
    out = {"OnMine": [], "OffLarge": [], "OffHill": []}
    with arcpy.da.SearchCursor(joined, ["class_lbl", ero_field, dep_field]) as cur:
        for lbl, e, d in cur:
            if lbl in out:
                ee = float(e or 0.0)
                dd = float(d or 0.0)
                out[lbl].append((ee, dd))
    return out


def _sigma_from_relsd(rel_sd):
    rel_sd = max(0.0, float(rel_sd or 0.0))
    if rel_sd == 0.0:
        return 0.0
    return math.sqrt(math.log(1.0 + rel_sd**2))


def _apply_meas_noise(rng, vals, rel_sd):
    """
    Multiplicative mean-1 lognormal noise on an array of volumes 'vals'.
    Returns noisy positive volumes; zeros stay zero.
    """
    if rel_sd <= 0:
        return vals
    sigma = _sigma_from_relsd(rel_sd)
    if sigma == 0:
        return vals
    # Draw lognormal with mean 1: mu = -0.5*sigma^2
    mu = -0.5 * (sigma**2)
    n = rng.lognormal(mean=mu, sigma=sigma, size=vals.size)
    out = vals * n
    # If any very small negatives or NaNs creep in numerically (shouldn't), fix:
    out = _np.where(out > 0, out, 0.0)
    return out


def _misclass_matrix(classes, cfg):
    """
    Build a CxC row-stochastic matrix P(observed→true).
    If symmetric: diag=1-p, off-diagonals split p equally across other two classes.
    Else: use provided matrix (validated).
    """
    C = len(classes)
    if cfg.get("mode","symmetric") == "symmetric" or cfg.get("matrix") is None:
        p = float(cfg.get("p", 0.0))
        p = max(0.0, min(0.999, p))
        m = _np.full((C, C), p / (C - 1.0))
        _np.fill_diagonal(m, 1.0 - p)
        return m
    else:
        M = _np.array(cfg["matrix"], dtype=float)
        assert M.shape == (C, C), "misclass.matrix must be 3x3"
        # Normalize rows just in case
        M = M / M.sum(axis=1, keepdims=True)
        return M


def _reassign_classes(rng, classes, lists_by_class, P_obs_to_true):
    """
    Given lists_by_class {label: list of tuples}, stochastically reassign each element
    from its observed class i to a sampled 'true' class j using row i of P.
    Returns a new dict {label: list of tuples} with same total count.
    """
    label_to_idx = {c:i for i,c in enumerate(classes)}
    idx_to_label = {i:c for c,i in label_to_idx.items()}
    out = {c: [] for c in classes}
    for c_obs, items in lists_by_class.items():
        i = label_to_idx[c_obs]
        pis = P_obs_to_true[i]
        # Precompute cumulative
        cum = _np.cumsum(pis)
        for t in items:
            r = rng.random()
            j = int(_np.searchsorted(cum, r, side="right"))
            c_true = idx_to_label[j]
            out[c_true].append(t)
    return out


def _summarize_dist(x):
    x = _np.asarray(x)
    x = x[_np.isfinite(x)]
    if x.size == 0:
        return {"median": _np.nan, "p2.5": _np.nan, "p16": _np.nan, "p84": _np.nan, "p97.5": _np.nan, "iqr": _np.nan}
    q = _np.quantile(x, [0.025, 0.16, 0.5, 0.84, 0.975])
    return {"median": float(q[2]), "p2.5": float(q[0]), "p16": float(q[1]), "p84": float(q[3]), "p97.5": float(q[4]),
            "iqr": float(_np.subtract(*_np.quantile(x, [0.75, 0.25]))) }


def _plot_hists(out_dir, classes, erosion_rates, deposition_rates):
    path_e = os.path.join(out_dir, "hist_rates_erosion.png")
    path_d = os.path.join(out_dir, "hist_rates_deposition.png")

    # Erosion
    _plt.figure(figsize=(8.5, 4.5), dpi=140)
    for k, c in enumerate(classes):
        _plt.hist(erosion_rates[c], bins=40, alpha=0.5, label=c, density=True)
    _plt.xlabel("Erosion rate (mm/kyr)")
    _plt.ylabel("Density")
    _plt.title("Bootstrap distributions — Erosion rate")
    _plt.legend()
    _plt.tight_layout()
    _plt.savefig(path_e)
    _plt.close()

    # Deposition
    _plt.figure(figsize=(8.5, 4.5), dpi=140)
    for k, c in enumerate(classes):
        _plt.hist(deposition_rates[c], bins=40, alpha=0.5, label=c, density=True)
    _plt.xlabel("Deposition rate (mm/kyr)")
    _plt.ylabel("Density")
    _plt.title("Bootstrap distributions — Deposition rate")
    _plt.legend()
    _plt.tight_layout()
    _plt.savefig(path_d)
    _plt.close()

    log(f"Wrote plots: {path_e}, {path_d}")


def run_bootstrap_uncertainty(records_by_class, W_m2yr, out_summary_csv, classes):
    """
    records_by_class: dict {class: [(E_m3, D_m3), ...]}
    W_m2yr: dict {class: m²·yr}  (denominator)
    out_summary_csv: path to the main summary; we use its folder for outputs
    """
    cfg = UNCERTAINTY
    n_boot = int(cfg["n_boot"])
    rng = _np.random.default_rng(int(cfg["random_seed"]))

    # Denominators
    W = {c: float(W_m2yr.get(c, 0.0)) for c in classes}
    W_all = sum(W.values())

    # Prep measurement error sigmas
    sigE = _sigma_from_relsd(cfg["meas_error"].get("erosion_rel_sd", 0.0))
    sigD = _sigma_from_relsd(cfg["meas_error"].get("deposition_rel_sd", 0.0))

    # Misclassification matrix
    P = _misclass_matrix(classes, cfg["misclass"])

    # Convert to arrays for speed
    # Also keep a concatenated ALL vector
    arrays_E = {c: _np.array([e for (e, _) in records_by_class.get(c, [])], dtype=float) for c in classes}
    arrays_D = {c: _np.array([d for (_, d) in records_by_class.get(c, [])], dtype=float) for c in classes}
    all_E = _np.concatenate([arrays_E[c] for c in classes]) if classes else _np.array([], dtype=float)
    all_D = _np.concatenate([arrays_D[c] for c in classes]) if classes else _np.array([], dtype=float)

    # Precompute bootstrap indices per class (sampling clumps with replacement)
    boot_idx = {c: rng.integers(0, arrays_E[c].size, size=(n_boot, arrays_E[c].size))
                if arrays_E[c].size > 0 else _np.zeros((n_boot, 0), dtype=int)
                for c in classes}

    # Storage
    rates_E = {c: _np.zeros(n_boot, dtype=float) for c in classes}
    rates_D = {c: _np.zeros(n_boot, dtype=float) for c in classes}
    rate_all_E = _np.zeros(n_boot, dtype=float)
    rate_all_D = _np.zeros(n_boot, dtype=float)

    # Bootstrap loop
    for b in range(n_boot):
        # Bootstrap sample of clumps by class
        sampled = {c: [] for c in classes}
        for c in classes:
            aE, aD = arrays_E[c], arrays_D[c]
            if aE.size == 0:
                continue
            idx = boot_idx[c][b]
            e_sample = aE[idx]
            d_sample = aD[idx]

            # measurement error (multiplicative lognormal)
            if sigE > 0 and e_sample.size > 0:
                muE = -0.5 * sigE**2
                e_sample = e_sample * rng.lognormal(mean=muE, sigma=sigE, size=e_sample.size)
            if sigD > 0 and d_sample.size > 0:
                muD = -0.5 * sigD**2
                d_sample = d_sample * rng.lognormal(mean=muD, sigma=sigD, size=d_sample.size)

            sampled[c] = list(zip(e_sample, d_sample))

        # Misclassification re-assignment
        if P is not None:
            sampled = _reassign_classes(rng, classes, sampled, P)

        # Tally sums by class
        sumE = {c: 0.0 for c in classes}
        sumD = {c: 0.0 for c in classes}
        for c in classes:
            if sampled[c]:
                e_arr = _np.fromiter((t[0] for t in sampled[c]), dtype=float, count=len(sampled[c]))
                d_arr = _np.fromiter((t[1] for t in sampled[c]), dtype=float, count=len(sampled[c]))
                sumE[c] = float(e_arr.sum())
                sumD[c] = float(d_arr.sum())

        # Convert to rates (mm/kyr): 1e6 * V / W
        for c in classes:
            w = W.get(c, 0.0)
            rates_E[c][b] = (1e6 * sumE[c] / w) if w > 0 else _np.nan
            rates_D[c][b] = (1e6 * sumD[c] / w) if w > 0 else _np.nan

        # ALL (misclassification cancels in numerator, but measurement error still present)
        # Construct ALL from concatenated arrays to preserve proper bootstrap-with-replacement
        # across ALL clumps: resample ALL the same way each iter for a simple approximation.
        # Here we aggregate the per-class samples:
        totE = sum(sumE.values())
        totD = sum(sumD.values())
        rate_all_E[b] = (1e6 * totE / W_all) if W_all > 0 else _np.nan
        rate_all_D[b] = (1e6 * totD / W_all) if W_all > 0 else _np.nan

    # Summaries
    stats_rows = []
    header = ["class",
              "rateE_median","rateE_p2.5","rateE_p16","rateE_p84","rateE_p97.5","rateE_IQR",
              "rateD_median","rateD_p2.5","rateD_p16","rateD_p84","rateD_p97.5","rateD_IQR",
              "n_clumps"]
    for c in classes:
        sE = _summarize_dist(rates_E[c])
        sD = _summarize_dist(rates_D[c])
        nC = len(records_by_class.get(c, []))
        stats_rows.append([
            c,
            sE["median"], sE["p2.5"], sE["p16"], sE["p84"], sE["p97.5"], sE["iqr"],
            sD["median"], sD["p2.5"], sD["p16"], sD["p84"], sD["p97.5"], sD["iqr"],
            nC
        ])

    # ALL row
    sE_all = _summarize_dist(rate_all_E)
    sD_all = _summarize_dist(rate_all_D)
    n_all = sum(len(records_by_class.get(c, [])) for c in classes)
    stats_rows.append([
        "ALL",
        sE_all["median"], sE_all["p2.5"], sE_all["p16"], sE_all["p84"], sE_all["p97.5"], sE_all["iqr"],
        sD_all["median"], sD_all["p2.5"], sD_all["p16"], sD_all["p84"], sD_all["p97.5"], sD_all["iqr"],
        n_all
    ])

    out_dir = os.path.dirname(out_summary_csv) or os.getcwd()
    out_csv = os.path.join(out_dir, "erosion_deposition_uncertainty.csv")
    import csv as _csv
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(header)
        for r in stats_rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r])
    log("Wrote: " + out_csv)

    # Plots
    if UNCERTAINTY.get("make_plots", True):
        _plot_hists(out_dir, classes,
                    {c: rates_E[c] for c in classes},
                    {c: rates_D[c] for c in classes})
# =================== END UNCERTAINTY + VIZ ADD-ON (BOOTSTRAP) ===================

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        try:
            arcpy.AddError(f"{e.__class__.__name__}: {e}")
            arcpy.AddError(traceback.format_exc())
        except Exception:
            pass
        raise