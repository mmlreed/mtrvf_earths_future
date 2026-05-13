# ==========================================================
# Along-flow slope above gully head (tiled for large multi-GB rasters)
# ArcGIS Pro / ArcPy
# ==========================================================
#
# Behavior: mimics Walker et al. (2024).
#   1) Start from seed points near gully heads
#   2) Trace short upslope path in DA/DEM space
#   3) Pick near-head cell by max DA in local upslope window
#   4) Enforce picked point elevation >= seed elevation
#   5) Compute slope stats along path segment above picked point
#
# ==========================================================

import os
import csv
import arcpy
import numpy as np

# ==================== CONFIG ====================
points_fc = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_gullies_final.shp"
id_field  = "EID"   # unique feature id; if not unique, uid_auto is created

# Epoch tuples: (epoch_name, DEM_raster, SLOPE_raster, DA_raster)
EPOCHS = [
    ("phase1",
     r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase1_dem_breached_leastcost.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase1_slp.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase1_drainage_area_fd8.tif"),
    ("phase2",
     r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase2_dem_5_breached_leastcost.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase2_slp.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase2_drainage_area_fd8.tif"),
    ("phase3",
     r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase3_dem_5_breached_leastcost.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase3_slp.tif",
     r"Y:\kentucky_topo_derivs\rowdy\rowdy_phase3_drainage_area_fd8.tif"),
]

out_dir = r"Y:\kentucky_gully_stats\rowdy\Slope_along_flow"
persist_gdb_name = "abovehead_flow_only.gdb"

# ---- Core controls ----
snap_radius_cells = 1          # 0 or 1 recommended
trace_max_steps   = 6
head_offset_cells = 1
idx_search_cells  = 4          # near-head window for max-DA pick
eval_length_cells = 6          # slope stats length along path

# Keep picked point local to trace start
max_shift_cells = 2            # Chebyshev distance cap from path[0]

# ---- FD8-soft trunk controls ----
# Keep candidates within fraction of local max DA, then lexicographic select.
da_keep_frac = 0.95            # stricter trunk: 0.95-0.98 ; looser: 0.90-0.94

# ---- Elevation guards ----
require_nondecreasing_elev = True
allow_step_drop_m = 0.05       # tiny DEM-noise tolerance
seed_min_gain_m   = -0.20      # traced cells cannot go much below seed

# Slope raster units
convert_slope_deg_to_m_per_m = True  # tan(deg)

# Picked point must be non-lower than seed
enforce_nonlower_than_seed = True
min_elev_delta_m = 0.0
max_elev_adjust_cells = 10

# If non-lower candidate is impossible:
# "seed" -> output seed geometry, still compute path-based slope stats when possible
# "skip" -> drop row
fallback_when_no_nonlower = "seed"

# QA path polylines
write_path_polylines = True
max_polylines_per_epoch = 20000

# ---- Large raster safety ----
tile_size_cells = 3072          # if needed: 1024, 768
tile_buffer_cells = None        # auto if None
# ======================================================


# -------------------- setup --------------------
arcpy.ResetEnvironments()
arcpy.env.overwriteOutput = True
for env_name in ["extent", "mask", "snapRaster", "cellSize", "outputCoordinateSystem"]:
    try:
        arcpy.ClearEnvironment(env_name)
    except Exception:
        pass

arcpy.CheckOutExtension("Spatial")
os.makedirs(out_dir, exist_ok=True)
scratch = arcpy.env.scratchGDB

try:
    arcpy.ClearWorkspaceCache_management()
except Exception:
    pass


# -------------------- constants/helpers --------------------
OFFS = [(-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1)]

def safe_name(s, maxlen=60):
    b = os.path.splitext(os.path.basename(str(s)))[0]
    b = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in b)
    if b and b[0].isdigit():
        b = "r_" + b
    return b[:maxlen].lower()

def fields_map(fc):
    return {f.name.lower(): (f.name, f.type) for f in arcpy.ListFields(fc)}

def make_unique_field_name(fc, base, ftype):
    existing = {f.name.lower() for f in arcpy.ListFields(fc)}
    name = base
    i = 1
    while name.lower() in existing:
        name = f"{base}_{i}"
        i += 1
    arcpy.AddField_management(fc, name, ftype)
    return name

def ensure_unique_id(fc, preferred_field):
    fmap = fields_map(fc)
    pf = preferred_field.lower()
    if pf in fmap:
        true_name, _typ = fmap[pf]
        seen = set()
        ok = True
        with arcpy.da.SearchCursor(fc, [true_name]) as cur:
            for (v,) in cur:
                if v is None or v in seen:
                    ok = False
                    break
                seen.add(v)
        if ok:
            return true_name

    uid = make_unique_field_name(fc, "uid_auto", "LONG")
    oid = arcpy.Describe(fc).OIDFieldName
    with arcpy.da.UpdateCursor(fc, [uid, oid]) as ucur:
        for row in ucur:
            row[0] = row[1]
            ucur.updateRow(row)
    return uid

def ensure_gdb(parent_dir, gdb_name):
    gdb_path = os.path.join(parent_dir, gdb_name)
    if not arcpy.Exists(gdb_path):
        arcpy.management.CreateFileGDB(parent_dir, gdb_name)
    return gdb_path

def overwrite_copy_features(in_fc, out_fc):
    if arcpy.Exists(out_fc):
        arcpy.management.Delete(out_fc)
    arcpy.management.CopyFeatures(in_fc, out_fc)

def _unit(dr, dc):
    n = (dr * dr + dc * dc) ** 0.5
    if n == 0:
        return 0.0, 0.0
    return dr / n, dc / n

def cheb_cell_dist(rc0, rc1):
    return max(abs(rc1[0] - rc0[0]), abs(rc1[1] - rc0[1]))


# -------------------- raster metadata + indexing --------------------
def raster_meta(ras_path):
    ras = arcpy.Raster(ras_path)
    d = arcpy.Describe(ras)
    return {
        "ras": ras,
        "path": ras_path,
        "ext": d.extent,
        "csx": float(d.meanCellWidth),
        "csy": float(d.meanCellHeight),
        "ncols": int(d.width),
        "nrows": int(d.height),
        "sr": d.spatialReference
    }

def assert_meta_aligned(a, b, what_a="raster A", what_b="raster B"):
    ok = True
    ok &= (a["nrows"] == b["nrows"] and a["ncols"] == b["ncols"])
    ok &= (abs(a["csx"] - b["csx"]) < 1e-9 and abs(a["csy"] - b["csy"]) < 1e-9)
    ok &= (abs(a["ext"].XMin - b["ext"].XMin) < 1e-9 and abs(a["ext"].YMin - b["ext"].YMin) < 1e-9)
    ok &= (abs(a["ext"].XMax - b["ext"].XMax) < 1e-9 and abs(a["ext"].YMax - b["ext"].YMax) < 1e-9)
    if not ok:
        raise RuntimeError(f"{what_a} and {what_b} are not aligned (extent/shape/cellsize mismatch).")

def read_raster_window(meta, row0, row1, col0, col1, nodata_to_nan=True):
    """
    Read window [row0:row1, col0:col1] in global row/col coordinates.
    row 0 is top (YMax side), matching xy_to_rc/rc_to_xy convention.
    """
    nrows_all = meta["nrows"]
    ncols_all = meta["ncols"]

    row0 = max(0, int(row0))
    col0 = max(0, int(col0))
    row1 = min(nrows_all, int(row1))
    col1 = min(ncols_all, int(col1))

    if row1 <= row0 or col1 <= col0:
        raise RuntimeError("Invalid window bounds for raster read.")

    nrows = row1 - row0
    ncols = col1 - col0

    # lower-left map coordinate of requested block
    llx = meta["ext"].XMin + col0 * meta["csx"]
    lly = meta["ext"].YMax - row1 * meta["csy"]
    ll = arcpy.Point(llx, lly)

    ndv = np.nan if nodata_to_nan else None
    arr = arcpy.RasterToNumPyArray(meta["ras"], ll, ncols, nrows, nodata_to_value=ndv).astype(np.float32)
    return arr, row0, col0

def xy_to_rc(x, y, ext, csx, csy, nrows, ncols):
    # row 0 at top (YMax side)
    col = int(np.floor((x - ext.XMin) / csx))
    row = int(np.floor((ext.YMax - y) / csy))
    if col < 0 or col >= ncols or row < 0 or row >= nrows:
        return None
    return row, col

def rc_to_xy(row, col, ext, csx, csy):
    # row 0 maps to YMax side
    x = ext.XMin + (col + 0.5) * csx
    y = ext.YMax - (row + 0.5) * csy
    return x, y


# -------------------- tracing / picking / stats --------------------
def snap_to_local_max_da(r0, c0, da, rad):
    if rad <= 0:
        return r0, c0
    rmin = max(0, r0 - rad)
    rmax = min(da.shape[0] - 1, r0 + rad)
    cmin = max(0, c0 - rad)
    cmax = min(da.shape[1] - 1, c0 + rad)
    win = da[rmin:rmax + 1, cmin:cmax + 1]
    if win.size == 0 or np.all(np.isnan(win)):
        return r0, c0
    k = int(np.nanargmax(win))
    rr, cc = np.unravel_index(k, win.shape)
    return rmin + rr, cmin + cc

def trace_upstream_mainstem_da(
    r_start, c_start, da, dem, max_steps=8,
    da_keep_frac=0.95,
    require_nondecreasing_elev=True,
    allow_step_drop_m=0.05,
    seed_z=np.nan,
    seed_min_gain_m=-0.20
):
    """
    FD8-friendly upstream tracing:
      - no strict DA monotonicity hard constraint
      - hard elevation guards
      - local trunk filter by DA (>= da_keep_frac * local max DA)
      - lexicographic selection: DA first, then continuity, then rise
    """
    path = [(r_start, c_start)]
    visited = {(r_start, c_start)}
    r, c = r_start, c_start
    prev_dir = None

    for _ in range(max_steps):
        z_cur = dem[r, c] if np.isfinite(dem[r, c]) else np.nan

        cand = []
        for dr, dc in OFFS:
            rn, cn = r + dr, c + dc
            if rn < 0 or rn >= da.shape[0] or cn < 0 or cn >= da.shape[1]:
                continue
            if (rn, cn) in visited:
                continue

            da_n = da[rn, cn]
            z_n = dem[rn, cn]
            if not np.isfinite(da_n) or not np.isfinite(z_n):
                continue

            dz = float(z_n - z_cur) if np.isfinite(z_cur) else 0.0

            # hard upslope guards
            if require_nondecreasing_elev and dz < -abs(float(allow_step_drop_m)):
                continue
            if np.isfinite(seed_z) and z_n < float(seed_z) + float(seed_min_gain_m):
                continue

            # continuity tie-breaker
            if prev_dir is None:
                turn_term = 1.0
            else:
                u1 = _unit(prev_dir[0], prev_dir[1])
                u2 = _unit(dr, dc)
                cosang = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
                turn_term = 0.5 * (cosang + 1.0)

            cand.append((float(da_n), float(turn_term), float(dz), rn, cn, dr, dc))

        if not cand:
            break

        # local DA trunk filter
        da_max = max(t[0] for t in cand)
        keep_thr = float(da_keep_frac) * da_max
        keep = [t for t in cand if t[0] >= keep_thr]
        if not keep:
            keep = cand

        # lexicographic: DA first, then continuity, then rise
        keep.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        _da, _turn, _dz, rn, cn, dr, dc = keep[0]

        r, c = rn, cn
        visited.add((r, c))
        path.append((r, c))
        prev_dir = (dr, dc)

    return path

def pick_idx_near_head_by_da(path, da, dem, seed_z, base_idx=1, search_cells=4, min_dz=0.0):
    """
    In near-head window, choose valid index with max DA.
    Valid => finite DA/DEM and z >= seed_z + min_dz.
    """
    if len(path) <= 1:
        return 0

    lo = max(1, min(int(base_idx), len(path) - 1))
    hi = min(len(path), lo + max(1, int(search_cells)))
    thr = seed_z + float(min_dz) if np.isfinite(seed_z) else -np.inf

    valid = []
    for i in range(lo, hi):
        r, c = path[i]
        zi = dem[r, c]
        ai = da[r, c]
        if np.isfinite(zi) and np.isfinite(ai) and zi >= thr:
            valid.append((float(ai), i))

    if not valid:
        return lo

    valid.sort(reverse=True)
    return int(valid[0][1])

def enforce_nonlower_idx(path, idx0, dem, seed_z, min_dz=0.0, max_adjust=10):
    """
    Ensure picked point elevation >= seed_z + min_dz.
    Try idx0 first, then move farther upslope to idx0 + max_adjust.
    """
    if idx0 < 0 or idx0 >= len(path):
        return None, "bad_idx"

    if not np.isfinite(seed_z):
        return idx0, "seed_z_nan_skip"

    thresh = seed_z + float(min_dz)
    hi = min(len(path), idx0 + max(1, int(max_adjust)) + 1)

    r, c = path[idx0]
    z0 = dem[r, c]
    if np.isfinite(z0) and z0 >= thresh:
        return idx0, "ok"

    for i in range(idx0 + 1, hi):
        r, c = path[i]
        zi = dem[r, c]
        if np.isfinite(zi) and zi >= thresh:
            return i, "elev_adjusted"

    return None, "no_nonlower_candidate"

def compute_segment_slope_stats(path, slp, start_idx, length_cells):
    if len(path) == 0:
        return None, None, None, None, 0

    i0 = max(0, min(int(start_idx), len(path) - 1))
    i1 = min(len(path), i0 + max(1, int(length_cells)))

    vals = np.array([slp[r, c] for (r, c) in path[i0:i1]], dtype=np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None, None, None, 0

    return (
        float(np.nanmean(vals)),
        float(np.nanmedian(vals)),
        float(np.nanpercentile(vals, 90)),
        float(np.nanmax(vals)),
        int(vals.size),
    )

def choose_seed_fallback_stats_start(path, dem, seed_z):
    """
    For seed fallback, start stats at first upslope-ish path cell when possible.
    """
    if len(path) <= 1:
        return 0
    if np.isfinite(seed_z):
        for i in range(1, len(path)):
            r, c = path[i]
            zi = dem[r, c]
            if np.isfinite(zi) and zi >= seed_z - 0.25:
                return i
    return 1


# -------------------- epoch processing --------------------
def create_outputs_for_epoch(points_fc_in, uid_field, epoch_name, dem_ras, slope_ras, da_ras, out_gdb):
    # ---------- metadata only ----------
    da_m  = raster_meta(da_ras)
    slp_m = raster_meta(slope_ras)
    dem_m = raster_meta(dem_ras)

    assert_meta_aligned(da_m, slp_m, "DA raster", "slope raster")
    assert_meta_aligned(da_m, dem_m, "DA raster", "DEM raster")

    ext = da_m["ext"]
    csx = da_m["csx"]
    csy = da_m["csy"]
    nrows = da_m["nrows"]
    ncols = da_m["ncols"]
    ras_sr = da_m["sr"]

    # auto buffer if not explicit
    if tile_buffer_cells is None:
        buf = int(max(4, snap_radius_cells + trace_max_steps + idx_search_cells + max_elev_adjust_cells + 2))
    else:
        buf = int(max(1, tile_buffer_cells))

    # Scratch points FC
    pts_scratch = arcpy.CreateUniqueName(f"pts_above_{safe_name(epoch_name)}", scratch)
    arcpy.management.CreateFeatureclass(
        os.path.dirname(pts_scratch),
        os.path.basename(pts_scratch),
        "POINT",
        spatial_reference=ras_sr
    )

    fmap = fields_map(points_fc_in)
    uid_true, uid_typ = fmap[uid_field.lower()]
    type_map = {
        "String": "TEXT", "Integer": "LONG", "SmallInteger": "SHORT",
        "Double": "DOUBLE", "Single": "FLOAT", "OID": "LONG", "GUID": "GUID"
    }

    arcpy.AddField_management(pts_scratch, uid_true, type_map.get(uid_typ, "TEXT"))
    arcpy.AddField_management(pts_scratch, "epoch", "TEXT", field_length=32)
    arcpy.AddField_management(pts_scratch, "status", "TEXT", field_length=200)
    arcpy.AddField_management(pts_scratch, "path_n", "LONG")
    arcpy.AddField_management(pts_scratch, "idx0", "LONG")
    arcpy.AddField_management(pts_scratch, "seed_z", "DOUBLE")
    arcpy.AddField_management(pts_scratch, "pick_z", "DOUBLE")
    arcpy.AddField_management(pts_scratch, "smean", "DOUBLE")
    arcpy.AddField_management(pts_scratch, "smed", "DOUBLE")
    arcpy.AddField_management(pts_scratch, "sp90", "DOUBLE")
    arcpy.AddField_management(pts_scratch, "smax", "DOUBLE")

    # Optional path FC
    path_fc = None
    path_rows = []
    if write_path_polylines:
        path_fc = arcpy.CreateUniqueName(f"path_{safe_name(epoch_name)}", scratch)
        arcpy.management.CreateFeatureclass(
            os.path.dirname(path_fc),
            os.path.basename(path_fc),
            "POLYLINE",
            spatial_reference=ras_sr
        )
        arcpy.AddField_management(path_fc, uid_true, type_map.get(uid_typ, "TEXT"))
        arcpy.AddField_management(path_fc, "epoch", "TEXT", field_length=32)
        arcpy.AddField_management(path_fc, "path_n", "LONG")

    # Project points to raster SR if needed
    sr_in = arcpy.Describe(points_fc_in).spatialReference
    pts_use = points_fc_in
    try:
        same = (sr_in.factoryCode == ras_sr.factoryCode)
    except Exception:
        same = (sr_in.name == ras_sr.name)

    if not same:
        pts_use = arcpy.CreateUniqueName("pts_prj", scratch)
        arcpy.management.Project(points_fc_in, pts_use, ras_sr)

    # ---------- bucket points by tile ----------
    outside = []   # (uid, x, y)
    buckets = {}   # (tr, tc) -> [(uid, x, y, r, c)]

    with arcpy.da.SearchCursor(pts_use, [uid_true, "SHAPE@XY"]) as cur:
        for uid, (x, y) in cur:
            rc = xy_to_rc(x, y, ext, csx, csy, nrows, ncols)
            if rc is None:
                outside.append((uid, x, y))
                continue
            r, c = rc
            tr = r // int(tile_size_cells)
            tc = c // int(tile_size_cells)
            buckets.setdefault((tr, tc), []).append((uid, x, y, r, c))

    rows = []
    n_outside = 0
    n_short = 0
    n_ok = 0
    n_seed_fallback = 0
    n_forced_seed = 0
    n_lines = 0

    out_fields = [
        uid_true, "epoch", "status", "path_n", "idx0", "seed_z", "pick_z",
        "smean", "smed", "sp90", "smax", "SHAPE@"
    ]

    with arcpy.da.InsertCursor(pts_scratch, out_fields) as icur:
        # outside points
        for uid, x, y in outside:
            status = "outside_extent"
            n_outside += 1
            pt = arcpy.PointGeometry(arcpy.Point(x, y), ras_sr)
            icur.insertRow([uid, epoch_name, status, 0, -1, None, None, None, None, None, None, pt])

            rows.append({
                "id": uid, "epoch": epoch_name, "status": status,
                "path_n": 0, "idx0": -1, "seed_z": "", "pick_z": "",
                "x_seed": x, "y_seed": y, "x_above": x, "y_above": y,
                "slope_mean": "", "slope_median": "", "slope_p90": "", "slope_max": ""
            })

        # process tiles
        for (tr, tc) in sorted(buckets.keys()):
            pts_tile = buckets[(tr, tc)]

            core_r0 = tr * int(tile_size_cells)
            core_c0 = tc * int(tile_size_cells)
            core_r1 = min(nrows, core_r0 + int(tile_size_cells))
            core_c1 = min(ncols, core_c0 + int(tile_size_cells))

            win_r0 = max(0, core_r0 - buf)
            win_c0 = max(0, core_c0 - buf)
            win_r1 = min(nrows, core_r1 + buf)
            win_c1 = min(ncols, core_c1 + buf)

            da,  rr0, cc0 = read_raster_window(da_m,  win_r0, win_r1, win_c0, win_c1, nodata_to_nan=True)
            slp, rr1, cc1 = read_raster_window(slp_m, win_r0, win_r1, win_c0, win_c1, nodata_to_nan=True)
            dem, rr2, cc2 = read_raster_window(dem_m, win_r0, win_r1, win_c0, win_c1, nodata_to_nan=True)

            if not (rr0 == rr1 == rr2 and cc0 == cc1 == cc2 and da.shape == slp.shape == dem.shape):
                raise RuntimeError("Window alignment mismatch among DA/slope/DEM reads.")

            if convert_slope_deg_to_m_per_m:
                slp = np.tan(np.deg2rad(slp)).astype(np.float32)

            for uid, x, y, rg, cg in pts_tile:
                status = "ok"

                r_seed = rg - rr0
                c_seed = cg - cc0

                if (r_seed < 0 or r_seed >= da.shape[0] or c_seed < 0 or c_seed >= da.shape[1]):
                    status = "outside_window_unexpected"
                    pt = arcpy.PointGeometry(arcpy.Point(x, y), ras_sr)
                    icur.insertRow([uid, epoch_name, status, 0, -1, None, None, None, None, None, None, pt])

                    rows.append({
                        "id": uid, "epoch": epoch_name, "status": status,
                        "path_n": 0, "idx0": -1, "seed_z": "", "pick_z": "",
                        "x_seed": x, "y_seed": y, "x_above": x, "y_above": y,
                        "slope_mean": "", "slope_median": "", "slope_p90": "", "slope_max": ""
                    })
                    continue

                seed_z = dem[r_seed, c_seed]
                seed_z_out = None if not np.isfinite(seed_z) else float(seed_z)

                # snap trace start to local max DA
                rs, cs = snap_to_local_max_da(r_seed, c_seed, da, snap_radius_cells)

                path = trace_upstream_mainstem_da(
                    rs, cs, da, dem,
                    max_steps=trace_max_steps,
                    da_keep_frac=da_keep_frac,
                    require_nondecreasing_elev=require_nondecreasing_elev,
                    allow_step_drop_m=allow_step_drop_m,
                    seed_z=seed_z,
                    seed_min_gain_m=seed_min_gain_m
                )

                if len(path) < 2:
                    status = "short_path"
                    n_short += 1

                idx0 = pick_idx_near_head_by_da(
                    path=path, da=da, dem=dem, seed_z=seed_z,
                    base_idx=max(1, head_offset_cells),
                    search_cells=idx_search_cells,
                    min_dz=min_elev_delta_m
                )

                # drift cap relative to path start
                floor_idx = 1 if len(path) > 1 else 0
                while idx0 > floor_idx and cheb_cell_dist(path[0], path[idx0]) > max_shift_cells:
                    idx0 -= 1

                # enforce non-lower index
                if enforce_nonlower_than_seed:
                    idx_enf, flag = enforce_nonlower_idx(
                        path=path,
                        idx0=idx0,
                        dem=dem,
                        seed_z=seed_z,
                        min_dz=min_elev_delta_m,
                        max_adjust=max_elev_adjust_cells
                    )
                    if idx_enf is None:
                        if fallback_when_no_nonlower.lower() == "seed":
                            status = (status + "|seed_fallback_no_nonlower") if status != "ok" else "seed_fallback_no_nonlower"
                            n_seed_fallback += 1

                            x_pick, y_pick = x, y
                            pick_z_out = seed_z_out
                            idx_out = -1

                            fb_i0 = choose_seed_fallback_stats_start(path, dem, seed_z)
                            smean, smed, sp90, smax, nvals = compute_segment_slope_stats(path, slp, fb_i0, eval_length_cells)
                            if nvals == 0:
                                status += "|no_slope_data"
                            else:
                                status += "|seed_geom_path_stats"

                            pt = arcpy.PointGeometry(arcpy.Point(x_pick, y_pick), ras_sr)
                            icur.insertRow([
                                uid, epoch_name, status, int(len(path)), idx_out,
                                seed_z_out, pick_z_out, smean, smed, sp90, smax, pt
                            ])

                            rows.append({
                                "id": uid, "epoch": epoch_name, "status": status,
                                "path_n": len(path), "idx0": idx_out,
                                "seed_z": "" if seed_z_out is None else f"{seed_z_out:.6f}",
                                "pick_z": "" if pick_z_out is None else f"{pick_z_out:.6f}",
                                "x_seed": x, "y_seed": y, "x_above": x_pick, "y_above": y_pick,
                                "slope_mean": "" if smean is None else f"{smean:.6f}",
                                "slope_median": "" if smed is None else f"{smed:.6f}",
                                "slope_p90": "" if sp90 is None else f"{sp90:.6f}",
                                "slope_max": "" if smax is None else f"{smax:.6f}",
                            })

                            if write_path_polylines and n_lines < max_polylines_per_epoch and len(path) > 1:
                                arr = arcpy.Array([
                                    arcpy.Point(*rc_to_xy(rr0 + rp, cc0 + cp, ext, csx, csy))
                                    for (rp, cp) in path
                                ])
                                line = arcpy.Polyline(arr, ras_sr)
                                path_rows.append((uid, epoch_name, int(len(path)), line))
                                n_lines += 1
                            continue
                        else:
                            continue
                    else:
                        idx0 = idx_enf
                        if flag == "elev_adjusted":
                            status = (status + "|elev_adjusted") if status != "ok" else "elev_adjusted"

                # final hard guard
                r_pick, c_pick = path[idx0]
                pick_z = dem[r_pick, c_pick]

                force_seed = False
                if enforce_nonlower_than_seed:
                    if (not np.isfinite(seed_z)) or (not np.isfinite(pick_z)) or (pick_z < seed_z + float(min_elev_delta_m)):
                        force_seed = True

                if force_seed:
                    if fallback_when_no_nonlower.lower() == "seed":
                        status = (status + "|forced_seed_nonlower") if status != "ok" else "forced_seed_nonlower"
                        n_forced_seed += 1

                        x_pick, y_pick = x, y
                        pick_z_out = seed_z_out
                        idx_out = -1

                        fb_i0 = choose_seed_fallback_stats_start(path, dem, seed_z)
                        smean, smed, sp90, smax, nvals = compute_segment_slope_stats(path, slp, fb_i0, eval_length_cells)
                        if nvals == 0:
                            status += "|no_slope_data"
                        else:
                            status += "|seed_geom_path_stats"

                        pt = arcpy.PointGeometry(arcpy.Point(x_pick, y_pick), ras_sr)
                        icur.insertRow([
                            uid, epoch_name, status, int(len(path)), idx_out,
                            seed_z_out, pick_z_out, smean, smed, sp90, smax, pt
                        ])

                        rows.append({
                            "id": uid, "epoch": epoch_name, "status": status,
                            "path_n": len(path), "idx0": idx_out,
                            "seed_z": "" if seed_z_out is None else f"{seed_z_out:.6f}",
                            "pick_z": "" if pick_z_out is None else f"{pick_z_out:.6f}",
                            "x_seed": x, "y_seed": y, "x_above": x_pick, "y_above": y_pick,
                            "slope_mean": "" if smean is None else f"{smean:.6f}",
                            "slope_median": "" if smed is None else f"{smed:.6f}",
                            "slope_p90": "" if sp90 is None else f"{sp90:.6f}",
                            "slope_max": "" if smax is None else f"{smax:.6f}",
                        })

                        if write_path_polylines and n_lines < max_polylines_per_epoch and len(path) > 1:
                            arr = arcpy.Array([
                                arcpy.Point(*rc_to_xy(rr0 + rp, cc0 + cp, ext, csx, csy))
                                for (rp, cp) in path
                            ])
                            line = arcpy.Polyline(arr, ras_sr)
                            path_rows.append((uid, epoch_name, int(len(path)), line))
                            n_lines += 1
                        continue
                    else:
                        continue

                # normal output
                pick_z_out = float(pick_z)
                smean, smed, sp90, smax, nvals = compute_segment_slope_stats(path, slp, idx0, eval_length_cells)
                if nvals == 0:
                    status = (status + "|no_slope_data") if status != "ok" else "no_slope_data"
                else:
                    n_ok += 1

                rg_pick = rr0 + r_pick
                cg_pick = cc0 + c_pick
                x_pick, y_pick = rc_to_xy(rg_pick, cg_pick, ext, csx, csy)
                pt = arcpy.PointGeometry(arcpy.Point(x_pick, y_pick), ras_sr)

                icur.insertRow([
                    uid, epoch_name, status, int(len(path)), int(idx0),
                    seed_z_out, pick_z_out, smean, smed, sp90, smax, pt
                ])

                rows.append({
                    "id": uid, "epoch": epoch_name, "status": status,
                    "path_n": len(path), "idx0": idx0,
                    "seed_z": "" if seed_z_out is None else f"{seed_z_out:.6f}",
                    "pick_z": "" if pick_z_out is None else f"{pick_z_out:.6f}",
                    "x_seed": x, "y_seed": y, "x_above": x_pick, "y_above": y_pick,
                    "slope_mean": "" if smean is None else f"{smean:.6f}",
                    "slope_median": "" if smed is None else f"{smed:.6f}",
                    "slope_p90": "" if sp90 is None else f"{sp90:.6f}",
                    "slope_max": "" if smax is None else f"{smax:.6f}",
                })

                if write_path_polylines and n_lines < max_polylines_per_epoch and len(path) > 1:
                    arr = arcpy.Array([
                        arcpy.Point(*rc_to_xy(rr0 + rp, cc0 + cp, ext, csx, csy))
                        for (rp, cp) in path
                    ])
                    line = arcpy.Polyline(arr, ras_sr)
                    path_rows.append((uid, epoch_name, int(len(path)), line))
                    n_lines += 1

    # write polylines (separate phase)
    if write_path_polylines and path_fc and path_rows:
        with arcpy.da.InsertCursor(path_fc, [uid_true, "epoch", "path_n", "SHAPE@"]) as picur:
            for pr in path_rows:
                picur.insertRow(pr)

    # persist outputs
    pts_out = os.path.join(out_gdb, f"abovehead_{safe_name(epoch_name)}")
    overwrite_copy_features(pts_scratch, pts_out)

    path_out = ""
    if write_path_polylines and path_fc and arcpy.Exists(path_fc):
        path_out = os.path.join(out_gdb, f"path_{safe_name(epoch_name)}")
        overwrite_copy_features(path_fc, path_out)

    # QA
    viol = 0
    for rr in rows:
        try:
            if rr["seed_z"] != "" and rr["pick_z"] != "":
                if float(rr["pick_z"]) < float(rr["seed_z"]) + float(min_elev_delta_m) - 1e-9:
                    viol += 1
        except Exception:
            pass

    print(
        f"[{epoch_name}] done: ok={n_ok}, outside={n_outside}, short={n_short}, "
        f"seed_fallback={n_seed_fallback}, forced_seed={n_forced_seed}, "
        f"points={len(rows)}, nonlower_viol={viol}, tiles={len(buckets)}"
    )
    return pts_out, path_out, rows


def write_epoch_csv(csv_path, rows):
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "id", "epoch", "status", "path_n", "idx0", "seed_z", "pick_z",
            "x_seed", "y_seed", "x_above", "y_above",
            "slope_mean", "slope_median", "slope_p90", "slope_max"
        ])
        for r in rows:
            w.writerow([
                r["id"], r["epoch"], r["status"], r["path_n"], r["idx0"], r["seed_z"], r["pick_z"],
                r["x_seed"], r["y_seed"], r["x_above"], r["y_above"],
                r["slope_mean"], r["slope_median"], r["slope_p90"], r["slope_max"]
            ])


# -------------------- main --------------------
def main():
    if not arcpy.Exists(points_fc):
        raise RuntimeError(f"Points not found: {points_fc}")

    for ep, dem, slp, da in EPOCHS:
        if not arcpy.Exists(dem):
            raise RuntimeError(f"DEM raster not found for {ep}: {dem}")
        if not arcpy.Exists(slp):
            raise RuntimeError(f"Slope raster not found for {ep}: {slp}")
        if not arcpy.Exists(da):
            raise RuntimeError(f"Drainage area raster not found for {ep}: {da}")

    out_gdb = ensure_gdb(out_dir, persist_gdb_name)
    print("Persisting vectors to:", out_gdb)

    pts_work = arcpy.CreateUniqueName("pts", scratch)
    arcpy.management.CopyFeatures(points_fc, pts_work)
    uid_on_points = ensure_unique_id(pts_work, id_field)

    manifest = os.path.join(out_dir, "flow_only_manifest.csv")
    all_rows = []

    with open(manifest, "w", newline="", encoding="utf-8") as mf:
        mw = csv.writer(mf)
        mw.writerow(["epoch", "abovehead_points_fc", "path_fc", "csv"])

        for epoch_name, dem_ras, slope_ras, da_ras in EPOCHS:
            print("\n=== Epoch:", epoch_name, "===")

            pts_out, path_out, rows = create_outputs_for_epoch(
                points_fc_in=pts_work,
                uid_field=uid_on_points,
                epoch_name=epoch_name,
                dem_ras=dem_ras,
                slope_ras=slope_ras,
                da_ras=da_ras,
                out_gdb=out_gdb
            )

            csv_epoch = os.path.join(out_dir, f"{safe_name(epoch_name)}_alongflow_slope.csv")
            write_epoch_csv(csv_epoch, rows)
            print("Wrote", csv_epoch)

            mw.writerow([epoch_name, pts_out, path_out, csv_epoch])
            all_rows.extend(rows)

    csv_all = os.path.join(out_dir, "all_epochs_alongflow_slope.csv")
    write_epoch_csv(csv_all, all_rows)

    print("\nWrote manifest:", manifest)
    print("Wrote combined:", csv_all)
    print("Done.")


if __name__ == "__main__":
    main()
