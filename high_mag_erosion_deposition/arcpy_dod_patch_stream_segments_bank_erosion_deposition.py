# -*- coding: utf-8 -*-
"""
Segmented bank-volume rates (m^3 / m / yr) from LiDAR DoD patch polygons.

Computes BOTH:
  - volumetric erosion rate per unit stream length  (from Ero_m3)
  - volumetric deposition rate per unit stream length (from Dep_m3)

Workflow
--------
1) Split flowlines into equal-length segments (default 2 km).
2) Select relevant patches (default class3 == 'OffLarge').
3) Convert patches to inside points and assign each patch to the nearest segment
   within a search radius (default 75 m) to avoid centerline-intersection issues.
4) Sum patch volumes by segment (erosion + deposition separately).
5) Compute segment rates:
      erosion_rate = sum(Ero_m3) / (segment_length_m * years)
      depos_rate   = sum(Dep_m3) / (segment_length_m * years)
6) Write segment feature class + CSVs + hotspot fields (P90/P95) for BOTH.

Notes
-----
- Assumes projected data (not geographic lat/lon).
- If epoch timing varies spatially, you can use tile fields to compute per-segment years
  (length-weighted by segment ∩ tile).
"""

import os
import csv
import traceback
from datetime import datetime, date

import arcpy
import numpy as np

arcpy.env.overwriteOutput = True

# --------------------------- USER CONFIG --------------------------------------

# Inputs
PATCH_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy.gdb\clumps_stats_enriched"       # polygons with volumes
FLOWLINES_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_NHDPlus_flowlines_4th_order_30_col_kysp.shp"  # clipped flowlines
OUT_GDB = r"Z:\lidar_dod_working\kentucky\rowdy\volume_stream_segments.gdb"

# Optional: dissolve touching flowlines before segmentation (recommended)
DISSOLVE_FLOWLINES = True

# Patch filtering
CLASS_FIELD = "class3"
CLASS_VALUE = "OffLarge"    # set to None to keep all classes

# Volume fields in PATCH_FC
EROSION_FIELD = "Ero_m3"
DEPOSITION_FIELD = "Dep_m3"

# If True, use abs() of volumes (common when volumes may be signed).
# If your Ero_m3 and Dep_m3 are already positive magnitudes, this is safe.
USE_ABS_VOLUME = True

# Segmentation controls (use one or both)
SEGMENT_LENGTH_M = 2000.0      # explicit segment length in meters; set None to use TARGET_N
TARGET_N_SEGMENTS = None       # e.g., 100; used only if SEGMENT_LENGTH_M is None
MIN_SEG_LEN_M = 250.0          # drop tiny tail segments below this length (meters); set 0 to keep all

# Assignment (patch -> segment)
ASSIGN_SEARCH_RADIUS_M = 75  # max centroid->segment distance to assign patch (meters)

# Time controls:
# Option A (simple): provide two epoch values (numeric years or parseable dates)
EPOCH1_VALUE = None  # e.g., "2016-03-10" or 2016
EPOCH2_VALUE = None  # e.g., "2022-11-05" or 2022

# Option B (if timing varies spatially): derive segment-specific years from tiles
USE_SEGMENT_SPECIFIC_TILE_YEARS = True
TILES_FC = r"Z:\lidar_dod_working\kentucky\Ky_DEM_Data_Tiles\Ky_DEM_Data_Tiles.shp"
TILE_YEAR1_FIELD = "Phase1_Yea"
TILE_YEAR2_FIELD = "Phase2_Yea"

# Fallback years if neither A nor B resolves
FALLBACK_GLOBAL_YEARS = None  # e.g., 6.2

# Outputs
OUT_SEGMENTS_NAME = "flow_segments_rates"
OUT_SEGMENT_CSV = r"Z:\lidar_dod_working\kentucky\rowdy\segment_rates.csv"
OUT_SUMMARY_CSV = r"Z:\lidar_dod_working\kentucky\rowdy\segment_rates_summary.csv"

# -----------------------------------------------------------------------------


def log(msg):
    try:
        arcpy.AddMessage(msg)
    except Exception:
        pass
    print(msg, flush=True)


def ensure_gdb(gdb_path):
    folder = os.path.dirname(gdb_path)
    if folder and (not os.path.isdir(folder)):
        os.makedirs(folder, exist_ok=True)
    if not arcpy.Exists(gdb_path):
        gname = os.path.splitext(os.path.basename(gdb_path))[0]
        arcpy.management.CreateFileGDB(folder or os.getcwd(), gname)


def scratch(name):
    """
    Return a unique path in a disk-based scratch.gdb (NOT in_memory).
    """
    ws = arcpy.env.scratchGDB
    if not ws or not arcpy.Exists(ws):
        base = arcpy.env.scratchFolder or os.environ.get("TEMP", os.getcwd())
        ws = os.path.join(base, "scratch.gdb")
        if not arcpy.Exists(ws):
            arcpy.management.CreateFileGDB(base, "scratch.gdb")
        arcpy.env.scratchGDB = ws
    return arcpy.CreateUniqueName(name, ws)


def field_exists(fc, fname):
    return fname.lower() in [f.name.lower() for f in arcpy.ListFields(fc)]


def meters_per_unit(fc_or_sr):
    if hasattr(fc_or_sr, "name") and hasattr(fc_or_sr, "type"):
        sr = fc_or_sr
    else:
        sr = arcpy.Describe(fc_or_sr).spatialReference
    try:
        mpu = float(getattr(sr, "metersPerUnit", 0.0))
    except Exception:
        mpu = 0.0
    return mpu


def assert_projected(fc):
    sr = arcpy.Describe(fc).spatialReference
    if sr is None or sr.type != "Projected":
        raise RuntimeError(
            f"{fc} is not in a projected CRS. Project to a local projected CRS first."
        )
    mpu = meters_per_unit(sr)
    if mpu <= 0:
        raise RuntimeError(f"Could not read metersPerUnit for {fc}.")
    return sr, mpu


def years_between(v1, v2):
    """
    Robust epoch-difference parser (years), tolerant of ints/floats/date strings.
    """
    def _to_year_number(v):
        try:
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
            if isinstance(v, str) and v.strip().isdigit():
                return float(v.strip())
        except Exception:
            pass
        return None

    def _to_datetime(v):
        if isinstance(v, datetime):
            return v
        if isinstance(v, date):
            return datetime(v.year, v.month, v.day)
        if isinstance(v, str):
            s = v.strip()
            for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%b-%Y", "%d/%m/%Y", "%Y"):
                try:
                    return datetime.strptime(s, fmt)
                except Exception:
                    pass
        return None

    y1 = _to_year_number(v1)
    y2 = _to_year_number(v2)
    if y1 is not None and y2 is not None:
        return max(0.0, y2 - y1)

    d1 = _to_datetime(v1)
    d2 = _to_datetime(v2)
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


def mean_years_from_tiles(tiles_fc, y1_field, y2_field):
    vals = []
    with arcpy.da.SearchCursor(tiles_fc, [y1_field, y2_field]) as cur:
        for y1, y2 in cur:
            yrs = years_between(y1, y2)
            if yrs > 0:
                vals.append(float(yrs))
    if not vals:
        return None
    return float(np.mean(vals))


def resolve_global_years():
    # Option A
    if EPOCH1_VALUE not in (None, "") and EPOCH2_VALUE not in (None, ""):
        y = years_between(EPOCH1_VALUE, EPOCH2_VALUE)
        if y > 0:
            return y

    # Option B fallback mean from tiles
    if (
        TILES_FC
        and arcpy.Exists(TILES_FC)
        and field_exists(TILES_FC, TILE_YEAR1_FIELD)
        and field_exists(TILES_FC, TILE_YEAR2_FIELD)
    ):
        y = mean_years_from_tiles(TILES_FC, TILE_YEAR1_FIELD, TILE_YEAR2_FIELD)
        if y and y > 0:
            return y

    # Explicit fallback
    if FALLBACK_GLOBAL_YEARS and float(FALLBACK_GLOBAL_YEARS) > 0:
        return float(FALLBACK_GLOBAL_YEARS)

    raise RuntimeError(
        "Could not resolve a positive years interval. Set EPOCH1_VALUE/EPOCH2_VALUE, "
        "or provide valid tile year fields, or set FALLBACK_GLOBAL_YEARS."
    )


def prepare_flowlines(flow_fc):
    """Optional dissolve + singlepart to reduce short-fragment artifacts."""
    sr, mpu = assert_projected(flow_fc)
    work = flow_fc

    if DISSOLVE_FLOWLINES:
        dsl = scratch("flow_diss")
        arcpy.management.Dissolve(
            work, dsl, multi_part="SINGLE_PART", unsplit_lines="DISSOLVE_LINES"
        )
        work = dsl

    sp = scratch("flow_sp")
    arcpy.management.MultipartToSinglepart(work, sp)
    return sp, sr, mpu


def total_length_m(flow_fc, mpu):
    tot = 0.0
    with arcpy.da.SearchCursor(flow_fc, ["SHAPE@LENGTH"]) as cur:
        for (L,) in cur:
            if L:
                tot += float(L) * mpu
    return tot


def build_segments(flow_fc, out_fc):
    flow_work, sr, mpu = prepare_flowlines(flow_fc)
    tot_m = total_length_m(flow_work, mpu)
    if tot_m <= 0:
        raise RuntimeError("Flowline length is zero after preprocessing.")

    seg_len_m = SEGMENT_LENGTH_M
    if seg_len_m in (None, 0):
        if not TARGET_N_SEGMENTS or TARGET_N_SEGMENTS <= 0:
            raise RuntimeError("Set SEGMENT_LENGTH_M or TARGET_N_SEGMENTS.")
        seg_len_m = tot_m / float(TARGET_N_SEGMENTS)

    if seg_len_m <= 0:
        raise RuntimeError("Segment length must be > 0.")

    seg_len_map = seg_len_m / mpu

    pts = scratch("split_pts")
    arcpy.management.GeneratePointsAlongLines(
        Input_Features=flow_work,
        Output_Feature_Class=pts,
        Point_Placement="DISTANCE",
        Distance=str(seg_len_map),
        Include_End_Points="NO_END_POINTS",
    )

    raw = scratch("segments_raw")
    npts = int(arcpy.management.GetCount(pts)[0])
    if npts > 0:
        arcpy.management.SplitLineAtPoint(
            in_features=flow_work,
            point_features=pts,
            out_feature_class=raw,
            search_radius=str(max(seg_len_map * 0.001, 0.001)),
        )
    else:
        arcpy.management.CopyFeatures(flow_work, raw)

    arcpy.management.MultipartToSinglepart(raw, out_fc)

    # Add fields
    for fn, ft in [("SEG_ID", "LONG"), ("SEG_LEN_M", "DOUBLE")]:
        if not field_exists(out_fc, fn):
            arcpy.management.AddField(out_fc, fn, ft)

    # Populate SEG_ID and SEG_LEN_M
    oid = arcpy.Describe(out_fc).OIDFieldName
    rows = []
    with arcpy.da.SearchCursor(out_fc, [oid, "SHAPE@LENGTH"]) as cur:
        for oidv, L in cur:
            rows.append((oidv, float(L or 0.0) * mpu))
    rows.sort(key=lambda x: x[0])
    oid_to_seg = {oidv: i + 1 for i, (oidv, _) in enumerate(rows)}

    with arcpy.da.UpdateCursor(out_fc, [oid, "SEG_ID", "SEG_LEN_M", "SHAPE@LENGTH"]) as cur:
        for oidv, sid, lm, L in cur:
            cur.updateRow([oidv, oid_to_seg[oidv], float(L or 0.0) * mpu, L])

    # Drop very short tails if desired
    dropped = 0
    if MIN_SEG_LEN_M and MIN_SEG_LEN_M > 0:
        lyr = "seg_lyr_tmp"
        arcpy.management.MakeFeatureLayer(out_fc, lyr)
        fld = arcpy.AddFieldDelimiters(out_fc, "SEG_LEN_M")
        arcpy.management.SelectLayerByAttribute(
            lyr, "NEW_SELECTION", f"{fld} < {float(MIN_SEG_LEN_M)}"
        )
        dropped = int(arcpy.management.GetCount(lyr)[0])
        if dropped > 0:
            arcpy.management.DeleteFeatures(lyr)

        # Re-number SEG_ID after deletion
        oid = arcpy.Describe(out_fc).OIDFieldName
        rows = []
        with arcpy.da.SearchCursor(out_fc, [oid]) as cur:
            for (oidv,) in cur:
                rows.append(oidv)
        rows.sort()
        renum = {oidv: i + 1 for i, oidv in enumerate(rows)}
        with arcpy.da.UpdateCursor(out_fc, [oid, "SEG_ID"]) as cur:
            for oidv, sid in cur:
                cur.updateRow([oidv, renum[oidv]])

    nseg = int(arcpy.management.GetCount(out_fc)[0])
    log(f"Flowline length total: {tot_m:,.1f} m")
    log(f"Segment length used:  {seg_len_m:,.1f} m")
    log(f"Segments created:     {nseg:,d} (dropped short tails: {dropped:,d})")
    return seg_len_m, tot_m, mpu


def add_or_reset_field(fc, field_name, field_type):
    if not field_exists(fc, field_name):
        arcpy.management.AddField(fc, field_name, field_type)


def assign_years_to_segments(segments_fc, mpu):
    """
    Adds/updates YEARS field in segments.
    - If USE_SEGMENT_SPECIFIC_TILE_YEARS=True and tile inputs are valid:
      years(seg) = length-weighted mean of years from segment∩tile pieces.
    - Else: constant global years.
    """
    add_or_reset_field(segments_fc, "YEARS", "DOUBLE")
    global_years = resolve_global_years()

    if (
        USE_SEGMENT_SPECIFIC_TILE_YEARS
        and TILES_FC
        and arcpy.Exists(TILES_FC)
        and field_exists(TILES_FC, TILE_YEAR1_FIELD)
        and field_exists(TILES_FC, TILE_YEAR2_FIELD)
    ):
        inter = scratch("seg_x_tiles")
        # segments first so output stays in segment CRS
        arcpy.analysis.Intersect([segments_fc, TILES_FC], inter, "ALL")

        num = {}
        den = {}
        with arcpy.da.SearchCursor(
            inter, ["SEG_ID", TILE_YEAR1_FIELD, TILE_YEAR2_FIELD, "SHAPE@LENGTH"]
        ) as cur:
            for sid, y1, y2, L in cur:
                if sid is None:
                    continue
                yrs = years_between(y1, y2)
                if yrs <= 0:
                    continue
                Lm = float(L or 0.0) * mpu
                if Lm <= 0:
                    continue
                sid = int(sid)
                num[sid] = num.get(sid, 0.0) + Lm * yrs
                den[sid] = den.get(sid, 0.0) + Lm

        assigned = 0
        with arcpy.da.UpdateCursor(segments_fc, ["SEG_ID", "YEARS"]) as cur:
            for sid, y in cur:
                sid = int(sid)
                if sid in den and den[sid] > 0:
                    val = num[sid] / den[sid]
                    assigned += 1
                else:
                    val = global_years
                cur.updateRow([sid, float(val)])

        log(
            f"Assigned segment-specific years from tiles for {assigned} segments; "
            f"fallback global years for the rest."
        )
    else:
        with arcpy.da.UpdateCursor(segments_fc, ["YEARS"]) as cur:
            for (y,) in cur:
                cur.updateRow([float(global_years)])
        log("Assigned constant YEARS to all segments.")

    log(f"Global years reference: {global_years:.4f}")


def prepare_patches_selected(patch_fc, out_fc):
    """
    Select patches by class (optional) and where at least one of (erosion, deposition) is not null.
    Adds numeric fields:
      - ERO_VOL_M3 (normalized erosion volume)
      - DEP_VOL_M3 (normalized deposition volume)
    """
    assert_projected(patch_fc)

    if not field_exists(patch_fc, EROSION_FIELD):
        raise RuntimeError(f"Missing erosion volume field: {EROSION_FIELD}")
    if not field_exists(patch_fc, DEPOSITION_FIELD):
        raise RuntimeError(f"Missing deposition volume field: {DEPOSITION_FIELD}")
    if CLASS_VALUE is not None and not field_exists(patch_fc, CLASS_FIELD):
        raise RuntimeError(f"Missing class field: {CLASS_FIELD}")

    lyr = "patch_lyr_tmp"
    arcpy.management.MakeFeatureLayer(patch_fc, lyr)

    parts = []

    if CLASS_VALUE is not None:
        f = arcpy.AddFieldDelimiters(patch_fc, CLASS_FIELD)
        sval = str(CLASS_VALUE).replace("'", "''")
        parts.append(f"{f} = '{sval}'")

    ef = arcpy.AddFieldDelimiters(patch_fc, EROSION_FIELD)
    df = arcpy.AddFieldDelimiters(patch_fc, DEPOSITION_FIELD)
    parts.append(f"({ef} IS NOT NULL OR {df} IS NOT NULL)")

    where = " AND ".join(parts)
    arcpy.management.SelectLayerByAttribute(lyr, "NEW_SELECTION", where)

    n = int(arcpy.management.GetCount(lyr)[0])
    if n == 0:
        raise RuntimeError(
            "No patches selected. Check CLASS_FIELD/CLASS_VALUE and volume fields."
        )

    arcpy.management.CopyFeatures(lyr, out_fc)

    add_or_reset_field(out_fc, "ERO_VOL_M3", "DOUBLE")
    add_or_reset_field(out_fc, "DEP_VOL_M3", "DOUBLE")

    with arcpy.da.UpdateCursor(
        out_fc, [EROSION_FIELD, DEPOSITION_FIELD, "ERO_VOL_M3", "DEP_VOL_M3"]
    ) as cur:
        for ero_raw, dep_raw, ero_norm, dep_norm in cur:
            e = float(ero_raw or 0.0)
            d = float(dep_raw or 0.0)
            if USE_ABS_VOLUME:
                e = abs(e)
                d = abs(d)
            # do NOT overwrite raw fields; only write normalized fields
            cur.updateRow([ero_raw, dep_raw, e, d])

    log(f"Selected patches: {n:,d}")
    return out_fc


def sum_patch_volumes_by_segment(patches_fc, segments_fc):
    """
    Assign patch inside-points to nearest segment (within ASSIGN_SEARCH_RADIUS_M)
    and sum ERO_VOL_M3 / DEP_VOL_M3 by SEG_ID.

    Returns:
      ero_by_seg: dict {seg_id: sum_ero_m3}
      dep_by_seg: dict {seg_id: sum_dep_m3}
      n_total, n_assigned, n_unassigned
    """
    if not field_exists(patches_fc, "ERO_VOL_M3") or not field_exists(patches_fc, "DEP_VOL_M3"):
        raise RuntimeError("Expected ERO_VOL_M3 and DEP_VOL_M3 fields not found in patches_fc.")

    pts = scratch("patch_pts")
    arcpy.management.FeatureToPoint(patches_fc, pts, "INSIDE")

    sj = scratch("pts_x_seg")
    arcpy.analysis.SpatialJoin(
        target_features=pts,
        join_features=segments_fc,
        out_feature_class=sj,
        join_operation="JOIN_ONE_TO_ONE",
        join_type="KEEP_ALL",
        match_option="CLOSEST",
        search_radius=f"{float(ASSIGN_SEARCH_RADIUS_M)} Meters",
    )

    ero_by_seg = {}
    dep_by_seg = {}
    n_total = 0
    n_assigned = 0
    n_unassigned = 0

    with arcpy.da.SearchCursor(sj, ["ERO_VOL_M3", "DEP_VOL_M3", "SEG_ID"]) as cur:
        for e, d, sid in cur:
            n_total += 1
            if sid in (None, ""):
                n_unassigned += 1
                continue
            sid = int(sid)
            n_assigned += 1
            ero_by_seg[sid] = ero_by_seg.get(sid, 0.0) + float(e or 0.0)
            dep_by_seg[sid] = dep_by_seg.get(sid, 0.0) + float(d or 0.0)

    return ero_by_seg, dep_by_seg, n_total, n_assigned, n_unassigned


def _thresholds_and_sorted(valid_rates):
    """
    valid_rates: list[float] (non-empty)
    Returns: (p90, p95, sorted_arr)
    """
    arr = np.array(valid_rates, dtype=float)
    p90 = float(np.percentile(arr, 90))
    p95 = float(np.percentile(arr, 95))
    sorted_arr = np.sort(arr)
    return p90, p95, sorted_arr


def _pct_rank(x, sorted_arr):
    # empirical CDF (%)
    return 100.0 * (np.searchsorted(sorted_arr, x, side="right") / float(sorted_arr.size))


def compute_rates_and_hotspots(segments_fc, ero_by_seg, dep_by_seg):
    """
    Adds/updates:
      Erosion (backward-compatible names):
        SUM_VOL_M3, RATE_M3_M_YR, PCT_RANK, HOT_P90, HOT_P95

      Deposition (new):
        SUM_DEP_M3, RATE_DEP_M3_M_YR, PCT_RANK_DEP, HOT_P90_DEP, HOT_P95_DEP
    """
    for fn, ft in [
        # erosion fields (existing names)
        ("SUM_VOL_M3", "DOUBLE"),
        ("RATE_M3_M_YR", "DOUBLE"),
        ("PCT_RANK", "DOUBLE"),
        ("HOT_P90", "SHORT"),
        ("HOT_P95", "SHORT"),
        # deposition fields (new)
        ("SUM_DEP_M3", "DOUBLE"),
        ("RATE_DEP_M3_M_YR", "DOUBLE"),
        ("PCT_RANK_DEP", "DOUBLE"),
        ("HOT_P90_DEP", "SHORT"),
        ("HOT_P95_DEP", "SHORT"),
    ]:
        add_or_reset_field(segments_fc, fn, ft)

    # pass 1: fill sums + rates, capture valid rates
    rates_ero = {}
    rates_dep = {}

    with arcpy.da.UpdateCursor(
        segments_fc,
        ["SEG_ID", "SEG_LEN_M", "YEARS", "SUM_VOL_M3", "RATE_M3_M_YR", "SUM_DEP_M3", "RATE_DEP_M3_M_YR"],
    ) as cur:
        for sid, Lm, yrs, sumE, rateE, sumD, rateD in cur:
            sid = int(sid)
            vE = float(ero_by_seg.get(sid, 0.0))
            vD = float(dep_by_seg.get(sid, 0.0))
            Lm = float(Lm or 0.0)
            yrs = float(yrs or 0.0)

            rE = (vE / (Lm * yrs)) if (Lm > 0 and yrs > 0) else None
            rD = (vD / (Lm * yrs)) if (Lm > 0 and yrs > 0) else None

            cur.updateRow([sid, Lm, yrs, vE, rE, vD, rD])
            rates_ero[sid] = rE
            rates_dep[sid] = rD

    valid_ero = [r for r in rates_ero.values() if r is not None and np.isfinite(r)]
    valid_dep = [r for r in rates_dep.values() if r is not None and np.isfinite(r)]

    if valid_ero:
        p90_ero, p95_ero, sorted_ero = _thresholds_and_sorted(valid_ero)
        log(f"P90 erosion threshold (m3/m/yr): {p90_ero:.6g}")
        log(f"P95 erosion threshold (m3/m/yr): {p95_ero:.6g}")
    else:
        p90_ero = p95_ero = None
        sorted_ero = None
        log("No valid erosion rates computed (cannot compute erosion hotspots).")

    if valid_dep:
        p90_dep, p95_dep, sorted_dep = _thresholds_and_sorted(valid_dep)
        log(f"P90 deposition threshold (m3/m/yr): {p90_dep:.6g}")
        log(f"P95 deposition threshold (m3/m/yr): {p95_dep:.6g}")
    else:
        p90_dep = p95_dep = None
        sorted_dep = None
        log("No valid deposition rates computed (cannot compute deposition hotspots).")

    # pass 2: percent ranks + hotspot flags
    with arcpy.da.UpdateCursor(
        segments_fc,
        ["SEG_ID", "RATE_M3_M_YR", "PCT_RANK", "HOT_P90", "HOT_P95",
         "RATE_DEP_M3_M_YR", "PCT_RANK_DEP", "HOT_P90_DEP", "HOT_P95_DEP"],
    ) as cur:
        for sid, rE, prE, h90E, h95E, rD, prD, h90D, h95D in cur:

            # erosion
            if rE is None or (not np.isfinite(float(rE))) or (sorted_ero is None):
                out_prE = None
                out_h90E = 0
                out_h95E = 0
            else:
                rE = float(rE)
                out_prE = _pct_rank(rE, sorted_ero)
                out_h90E = 1 if (p90_ero is not None and rE >= p90_ero) else 0
                out_h95E = 1 if (p95_ero is not None and rE >= p95_ero) else 0

            # deposition
            if rD is None or (not np.isfinite(float(rD))) or (sorted_dep is None):
                out_prD = None
                out_h90D = 0
                out_h95D = 0
            else:
                rD = float(rD)
                out_prD = _pct_rank(rD, sorted_dep)
                out_h90D = 1 if (p90_dep is not None and rD >= p90_dep) else 0
                out_h95D = 1 if (p95_dep is not None and rD >= p95_dep) else 0

            cur.updateRow([sid, rE, out_prE, out_h90E, out_h95E, rD, out_prD, out_h90D, out_h95D])


def write_segment_csv(segments_fc, out_csv):
    out_dir = os.path.dirname(out_csv)
    if out_dir and (not os.path.isdir(out_dir)):
        os.makedirs(out_dir, exist_ok=True)

    fields = [
        "SEG_ID", "SEG_LEN_M", "YEARS",
        # erosion (existing names)
        "SUM_VOL_M3", "RATE_M3_M_YR", "PCT_RANK", "HOT_P90", "HOT_P95",
        # deposition (new)
        "SUM_DEP_M3", "RATE_DEP_M3_M_YR", "PCT_RANK_DEP", "HOT_P90_DEP", "HOT_P95_DEP",
    ]

    rows = []
    with arcpy.da.SearchCursor(segments_fc, fields) as cur:
        for r in cur:
            rows.append(list(r))

    # sort by descending erosion rate (None last)
    erosion_rate_idx = fields.index("RATE_M3_M_YR")
    rows.sort(key=lambda x: (-1e308 if x[erosion_rate_idx] is None else -float(x[erosion_rate_idx])))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

    return fields, rows


def write_summary_csv(fields, rows, out_csv, seg_len_used_m, n_patches_total, n_patches_assigned, n_patches_unassigned):
    out_dir = os.path.dirname(out_csv)
    if out_dir and (not os.path.isdir(out_dir)):
        os.makedirs(out_dir, exist_ok=True)

    idx_rate_ero = fields.index("RATE_M3_M_YR")
    idx_rate_dep = fields.index("RATE_DEP_M3_M_YR")
    idx_sum_ero = fields.index("SUM_VOL_M3")
    idx_sum_dep = fields.index("SUM_DEP_M3")

    rates_ero = [float(r[idx_rate_ero]) for r in rows if r[idx_rate_ero] is not None]
    rates_dep = [float(r[idx_rate_dep]) for r in rows if r[idx_rate_dep] is not None]

    n_seg = len(rows)

    summary = {
        "n_segments": n_seg,
        "segment_length_m_used": float(seg_len_used_m),

        "n_patches_total_selected": int(n_patches_total),
        "n_patches_assigned_to_segments": int(n_patches_assigned),
        "n_patches_unassigned": int(n_patches_unassigned),

        "sum_erosion_volume_m3_all_segments": float(np.nansum([float(r[idx_sum_ero] or 0.0) for r in rows])),
        "sum_deposition_volume_m3_all_segments": float(np.nansum([float(r[idx_sum_dep] or 0.0) for r in rows])),
    }

    def _add_rate_stats(prefix, rates):
        if not rates:
            summary[f"{prefix}_mean_m3_m_yr"] = None
            summary[f"{prefix}_median_m3_m_yr"] = None
            summary[f"{prefix}_p75_m3_m_yr"] = None
            summary[f"{prefix}_p90_m3_m_yr"] = None
            summary[f"{prefix}_p95_m3_m_yr"] = None
            summary[f"{prefix}_p99_m3_m_yr"] = None
            summary[f"{prefix}_max_m3_m_yr"] = None
            summary[f"{prefix}_n_segments_nonzero_rate"] = 0
            return

        arr = np.array(rates, dtype=float)
        summary[f"{prefix}_mean_m3_m_yr"] = float(np.mean(arr))
        summary[f"{prefix}_median_m3_m_yr"] = float(np.median(arr))
        summary[f"{prefix}_p75_m3_m_yr"] = float(np.percentile(arr, 75))
        summary[f"{prefix}_p90_m3_m_yr"] = float(np.percentile(arr, 90))
        summary[f"{prefix}_p95_m3_m_yr"] = float(np.percentile(arr, 95))
        summary[f"{prefix}_p99_m3_m_yr"] = float(np.percentile(arr, 99))
        summary[f"{prefix}_max_m3_m_yr"] = float(np.max(arr))
        summary[f"{prefix}_n_segments_nonzero_rate"] = int(np.sum(arr > 0))

    _add_rate_stats("erosion_rate", rates_ero)
    _add_rate_stats("deposition_rate", rates_dep)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in summary.items():
            w.writerow([k, v])


def main():
    ensure_gdb(OUT_GDB)

    if not arcpy.Exists(PATCH_FC):
        raise RuntimeError(f"PATCH_FC not found: {PATCH_FC}")
    if not arcpy.Exists(FLOWLINES_FC):
        raise RuntimeError(f"FLOWLINES_FC not found: {FLOWLINES_FC}")

    # Validate projected coordinate systems
    _, _ = assert_projected(FLOWLINES_FC)
    _, _ = assert_projected(PATCH_FC)

    out_segments_fc = os.path.join(OUT_GDB, OUT_SEGMENTS_NAME)
    if arcpy.Exists(out_segments_fc):
        arcpy.management.Delete(out_segments_fc)

    # 1) Segments
    seg_len_used_m, total_len_m, mpu = build_segments(FLOWLINES_FC, out_segments_fc)

    # 2) Years
    assign_years_to_segments(out_segments_fc, mpu)

    # 3) Patch selection + normalized volume fields
    patch_sel = scratch("patch_sel")
    prepare_patches_selected(PATCH_FC, patch_sel)

    # 4) Assign patches to segments + sum volumes
    ero_by_seg, dep_by_seg, n_tot, n_assigned, n_unassigned = sum_patch_volumes_by_segment(
        patch_sel, out_segments_fc
    )
    log(f"Patches assigned: {n_assigned:,d}/{n_tot:,d}  (unassigned: {n_unassigned:,d})")

    # 5) Compute rates + hotspot flags (erosion + deposition)
    compute_rates_and_hotspots(out_segments_fc, ero_by_seg, dep_by_seg)

    # 6) CSV outputs
    fields, rows = write_segment_csv(out_segments_fc, OUT_SEGMENT_CSV)
    write_summary_csv(fields, rows, OUT_SUMMARY_CSV, seg_len_used_m, n_tot, n_assigned, n_unassigned)

    log(f"Wrote segment FC: {out_segments_fc}")
    log(f"Wrote segment CSV: {OUT_SEGMENT_CSV}")
    log(f"Wrote summary CSV: {OUT_SUMMARY_CSV}")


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