
# Robust stats over per-clump metrics by class (OnMine/OffLarge/OffHill).
# Inputs: either ENRICHED_FC (preferred) OR (CLUMPS_FC + CLUMP_CSV + join fields).
# Recomputes exposure areas (km²) using DoD NoData-aware footprint.

# ------------------------------ CONFIG ---------------------------------------
# Option A (preferred): point to the already-joined feature class with class labels & metrics
ENRICHED_FC = None

# Option B: if ENRICHED_FC is None, provide these and the script will join on the fly
CLUMPS_FC          = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_erosion_features_30_columns.shp"
CLUMP_FC_ID_FIELD  = "Id"
CLUMP_CSV          = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_dod_clump_stats.csv"
CLUMP_CSV_ID_FIELD = "Id"

# Masks to compute exposure areas (km²) and DoD raster for valid-data footprint
AOI_FC   = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_split_30_columns.shp"                         # whole study extent
MINES_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_mines_pericak_30_columns_with_adds_buffer_100m_erased.shp"       # mined area mask
RIVER_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_NHDPlus_flowlines_4th_order_buffer_50m_30_columns.shp"           # large-river buffer mask

DOD_RASTER = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase2_1_diff.tif"  # DoD; values are meters

# Fields / classes
CLASS_FIELD_NAME = "class3"  # expected values: OnMine / OffLarge / OffHill
CLASSES = ("OnMine","OffLarge","OffHill")

# Stats knobs
OUT_PREFIX = "clumps_stats"
PERM_N     = 2000     # permutations for δ and class contrasts (set 0 to skip)
BOOT_N     = 1000     # bootstraps (set 0 to skip)
USE_LOG_METRICS = True  # log10 transform for per-clump distributions (not for totals)
NOISE_FRAC = 0.05     # log-normal jitter in bootstrap

# Output directory (defaults to CSV folder if using Option B; else GDB folder; else CWD)
OUT_DIR = r"Z:\lidar_dod_working\kentucky\rowdy\erosion"
# -----------------------------------------------------------------------------


import os, csv, math, traceback
import numpy as np
import arcpy
from arcpy.sa import Raster, Con, IsNull, SetNull

def log(msg):
    try: arcpy.AddMessage(msg)
    except Exception: pass
    try: print(msg, flush=True)
    except Exception: pass

def meters_per_unit(spref):
    try:
        v = float(getattr(spref, "metersPerUnit", 1.0))
        return v if v > 0 else 1.0
    except Exception:
        return 1.0

def import_csv_to_memory(csv_path, out_name="clump_csv"):
    mem = os.path.join("in_memory", out_name)
    if arcpy.Exists(mem): arcpy.management.Delete(mem)
    try:
        return arcpy.conversion.TableToTable(csv_path, "in_memory", out_name).getOutput(0)
    except Exception:
        return arcpy.management.CopyRows(csv_path, mem).getOutput(0)

def build_masks(aoi_fc, mines_fc, river_fc, out_ws):
    """Return (onmine, offlarge, offhill) masks as feature classes in out_ws."""
    onmine = os.path.join(out_ws, "mask_onmine")
    offlr  = os.path.join(out_ws, "mask_offlarge")
    offhl  = os.path.join(out_ws, "mask_offhill")
    for p in (onmine, offlr, offhl):
        if arcpy.Exists(p): arcpy.management.Delete(p)

    # OnMine = AOI ∩ Mines (dissolved)
    onm_tmp = os.path.join(out_ws, "mask_onmine_tmp")
    for p in (onm_tmp,):
        if arcpy.Exists(p): arcpy.management.Delete(p)
    arcpy.analysis.Intersect([aoi_fc, mines_fc], onm_tmp, "ALL")
    arcpy.management.Dissolve(onm_tmp, onmine, multi_part="SINGLE_PART")

    # OffLarge = (AOI ∩ RiverCorridors) \ OnMine
    riv_aoi  = os.path.join(out_ws, "mask_riv_aoi")
    offlr_tmp = os.path.join(out_ws, "mask_offlarge_tmp")
    for p in (riv_aoi, offlr_tmp):
        if arcpy.Exists(p): arcpy.management.Delete(p)
    arcpy.analysis.Intersect([aoi_fc, river_fc], riv_aoi, "ALL")
    arcpy.analysis.Erase(riv_aoi, onmine, offlr_tmp)
    arcpy.management.Dissolve(offlr_tmp, offlr, multi_part="SINGLE_PART")

    # OffHill = AOI \ (OnMine ∪ OffLarge) via Merge→Dissolve
    merge_ml  = os.path.join(out_ws, "mask_merge")
    union_ml  = os.path.join(out_ws, "mask_union")
    offhl_tmp = os.path.join(out_ws, "mask_offhill_tmp")
    for p in (merge_ml, union_ml, offhl_tmp):
        if arcpy.Exists(p): arcpy.management.Delete(p)
    arcpy.management.Merge([onmine, offlr], merge_ml)
    arcpy.management.Dissolve(merge_ml, union_ml, multi_part="SINGLE_PART")
    arcpy.analysis.Erase(aoi_fc, union_ml, offhl_tmp)
    arcpy.management.Dissolve(offhl_tmp, offhl, multi_part="SINGLE_PART")
    return onmine, offlr, offhl

def area_km2_in_valid(mask_fc, dod_raster):
    """Area (km²) of mask_fc limited to cells where DoD is not NoData."""
    # Rasterize mask to DoD grid; count valid cells
    r = Raster(dod_raster)
    # cell size in raster units
    csx = float(arcpy.GetRasterProperties_management(r, "CELLSIZEX").getOutput(0))
    csy = float(arcpy.GetRasterProperties_management(r, "CELLSIZEY").getOutput(0))
    # mask raster: 1 where mask polygon, else NoData
    mask_r = arcpy.sa.Rasterize(mask_fc, template=r, cellsize=csx)
    mask_r = Con(IsNull(mask_r), 0, 1)  # turn NoData to 0, mask to 1
    valid  = Con(IsNull(r), 0, 1)
    both   = mask_r * valid
    n_valid = int(arcpy.management.GetRasterProperties(both, "SUM").getOutput(0))
    # convert to km^2
    # map units → meters
    r_mpu = meters_per_unit(r.spatialReference)
    cell_area_m2 = (csx * r_mpu) * (csy * r_mpu)
    return (n_valid * cell_area_m2) / 1e6  # → km²

# ---------- stats helpers (SciPy optional; pure-Python fallbacks) ------------
rng = np.random.default_rng(123)
try:
    from scipy.stats import kruskal, mannwhitneyu, rankdata
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False
    

def _rankdata(x):
    if HAVE_SCIPY: return rankdata(x)
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x)+1, dtype=float)
    # average ties
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]: j += 1
        ranks[order[i:j]] = np.mean(np.arange(i+1, j+1, dtype=float))
        i = j
    return ranks

def mwu_test(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x)==0 or len(y)==0: return np.nan, np.nan
    if HAVE_SCIPY:
        u, p = mannwhitneyu(x, y, alternative="two-sided")
        return float(u), float(p)
    # fallback: normal approx
    n1, n2 = len(x), len(y)
    rx = _rankdata(np.r_[x, y])[:n1]
    ry = _rankdata(np.r_[x, y])[n1:]
    U1 = np.sum(rx) - n1*(n1+1)/2.0
    U2 = np.sum(ry) - n2*(n2+1)/2.0
    U = min(U1, U2)
    mu = n1*n2/2.0
    sigma = math.sqrt(n1*n2*(n1+n2+1)/12.0)
    z = (U - mu)/sigma if sigma>0 else 0.0
    # two-sided p via normal CDF (approx)
    p = 2.0*(0.5 - 0.5*math.erf(abs(z)/math.sqrt(2)))
    return float(U), float(p)

def kw_test(groups):
    # groups: list of arrays
    flat = np.concatenate([g for g in groups if len(g)>0])
    if len(flat)==0: return np.nan, np.nan
    if HAVE_SCIPY:
        H, p = kruskal(*groups)
        return float(H), float(p)
    # fallback
    ranks = _rankdata(flat)
    n = len(flat)
    start = 0
    ss = 0.0
    for g in groups:
        m = len(g)
        if m==0: continue
        rbar = np.mean(ranks[start:start+m])
        ss += m*(rbar - (n+1)/2.0)**2
        start += m
    H = 12.0*ss/(n*(n+1))
    # p-value via chi-square with k-1 df is omitted in fallback
    return float(H), np.nan

def cliffs_delta(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x)==0 or len(y)==0: return np.nan
    # O(n log n) via sorting
    xs = np.sort(x); ys = np.sort(y)
    i = j = 0
    gt = lt = eq = 0
    while i < len(xs) and j < len(ys):
        if xs[i] < ys[j]:
            lt += len(ys) - j; i += 1
        elif xs[i] > ys[j]:
            gt += len(ys) - j; i += 1
        else:
            # ties: count block length in ys
            k = j
            while k < len(ys) and ys[k] == xs[i]: k += 1
            eq += k - j
            i += 1
    n = len(x)*len(y)
    return (gt - lt)/float(n) if n>0 else np.nan

def A_from_delta(delta):
    # Vargha–Delaney A = (delta + 1)/2
    if not np.isfinite(delta): return np.nan
    return 0.5*(delta + 1.0)

def bh_fdr(pvals, alpha=0.05):
    p = np.array(pvals, float)
    n = len(p)
    idx = np.argsort(p)
    thr = alpha * np.arange(1, n+1)/n
    passed = p[idx] <= thr
    out = np.zeros_like(p, dtype=bool)
    if np.any(passed):
        kmax = np.max(np.where(passed)[0])
        out[idx[:kmax+1]] = True
    return out

def perm_pvalue_delta(x_raw, y_raw, B=2000):
    x = np.asarray(x_raw, float); y = np.asarray(y_raw, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x)==0 or len(y)==0: return np.nan, np.nan
    obs = cliffs_delta(x, y)
    pooled = np.r_[x, y]; n = len(x); cnt = 1
    for _ in range(B-1):
        rng.shuffle(pooled)
        d = cliffs_delta(pooled[:n], pooled[n:])
        if abs(d) >= abs(obs): cnt += 1
    return obs, cnt/float(B)

def bootstrap_delta(x_raw, y_raw, B=1000, noise_frac=0.05):
    x = np.asarray(x_raw, float); y = np.asarray(y_raw, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x)==0 or len(y)==0:
        return dict(delta_mean=np.nan, delta_ci_lo=np.nan, delta_ci_hi=np.nan,
                    median_diff_mean=np.nan, median_diff_ci_lo=np.nan, median_diff_ci_hi=np.nan)
    deltas=[]; meddiff=[]
    for _ in range(B):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        xb = np.exp(np.log(xb + 1e-12) + rng.normal(0, noise_frac, size=xb.shape))
        yb = np.exp(np.log(yb + 1e-12) + rng.normal(0, noise_frac, size=yb.shape))
        deltas.append(cliffs_delta(xb, yb))
        meddiff.append(np.nanmedian(yb) - np.nanmedian(xb))
    d = np.array(deltas); m = np.array(meddiff)
    return dict(
        delta_mean=float(np.nanmean(d)),
        delta_ci_lo=float(np.nanpercentile(d, 2.5)),
        delta_ci_hi=float(np.nanpercentile(d, 97.5)),
        median_diff_mean=float(np.nanmean(m)),
        median_diff_ci_lo=float(np.nanpercentile(m, 2.5)),
        median_diff_ci_hi=float(np.nanpercentile(m, 97.5)),
    )

def perm_boot_classdiff(v1, v2, area1, area2, Bp=2000, Bb=1000, noise_frac=0.05, kind="intensity"):
    v1 = np.asarray(v1, float); v2 = np.asarray(v2, float)
    v1 = v1[np.isfinite(v1)]; v2 = v2[np.isfinite(v2)]
    if kind == "intensity":
        def S(x, A): return np.nansum(x)/(A + 1e-12)
    elif kind == "total":
        def S(x, A): return np.nansum(x)
    else:
        raise ValueError("kind must be 'intensity' or 'total'")

    obs = S(v2, area2) - S(v1, area1)
    # permutation on labels
    pooled = np.r_[v1, v2]
    n1 = len(v1)
    cnt = 1  # include observed
    for _ in range(max(Bp-1, 0)):
        rng.shuffle(pooled)
        x = pooled[:n1]; y = pooled[n1:]
        if abs(S(y, area2) - S(x, area1)) >= abs(obs): cnt += 1
    p_perm = cnt/float(max(Bp, 1))
    # bootstrap CI
    diffs=[]; same=0
    for _ in range(max(Bb, 0)):
        xb = rng.choice(v1, size=len(v1), replace=True)
        yb = rng.choice(v2, size=len(v2), replace=True)
        xb = np.exp(np.log(xb + 1e-12) + rng.normal(0, noise_frac, size=xb.shape))
        yb = np.exp(np.log(yb + 1e-12) + rng.normal(0, noise_frac, size=yb.shape))
        d = S(yb, area2) - S(xb, area1)
        diffs.append(d)
        if np.sign(d) == np.sign(obs): same += 1
    diffs = np.array(diffs)
    return dict(obs=obs,
                boot_mean=float(np.nanmean(diffs)),
                boot_lo=float(np.nanpercentile(diffs, 2.5)),
                boot_hi=float(np.nanpercentile(diffs, 97.5)),
                boot_prop_same_sign=float(same/float(max(Bb,1))),
                p_perm=float(p_perm))

def bootstrap_intensity_per_class(vals_dict, areas_km2, metric_label,
                                  B=BOOT_N, noise_frac=NOISE_FRAC):
    """
    Bootstrap per-class intensity CI (m^3/km^2) for one metric (erosion or deposition).
    vals_dict : dict[class] -> 1D array of positive clump volumes (m^3)
    areas_km2 : dict[class] -> exposure area (km^2)
    metric_label : string placed in the "metric" column (e.g., "erosion_m3" or "deposition_m3")
    Returns: list[dict] with keys:
        metric, class, area_km2, n_clumps_pos, obs_intensity_m3_per_km2,
        boot_mean, boot_median, boot_ci_lo, boot_ci_hi, boot_sd
    """
    rows = []
    for cls, vols in vals_dict.items():
        vols = np.asarray(vols, float)
        vols = vols[np.isfinite(vols) & (vols > 0)]
        A = float(areas_km2.get(cls, np.nan))
        obs_intensity = (float(np.nansum(vols)) / (A + 1e-12)) if np.isfinite(A) and A > 0 else np.nan

        if (len(vols) == 0) or (not np.isfinite(A)) or (A <= 0) or (B <= 0):
            rows.append({
                "metric": metric_label, "class": cls, "area_km2": A,
                "n_clumps_pos": int(len(vols)),
                "obs_intensity_m3_per_km2": obs_intensity,
                "boot_mean": np.nan, "boot_median": np.nan,
                "boot_ci_lo": np.nan, "boot_ci_hi": np.nan, "boot_sd": np.nan,
            })
            continue

        sims = []
        for _ in range(B):
            xb = rng.choice(vols, size=len(vols), replace=True)
            # smoothed bootstrap in log-space (consistent with other bootstraps)
            xb = np.exp(np.log(xb + 1e-12) + rng.normal(0, noise_frac, size=xb.shape))
            sims.append(float(np.nansum(xb) / (A + 1e-12)))
        sims = np.array(sims, float)

        rows.append({
            "metric": metric_label, "class": cls, "area_km2": A,
            "n_clumps_pos": int(len(vols)),
            "obs_intensity_m3_per_km2": obs_intensity,
            "boot_mean": float(np.nanmean(sims)),
            "boot_median": float(np.nanmedian(sims)),
            "boot_ci_lo": float(np.nanpercentile(sims, 2.5)),
            "boot_ci_hi": float(np.nanpercentile(sims, 97.5)),
            "boot_sd": float(np.nanstd(sims, ddof=1)),
        })
    return rows

def pick_field(fc, *names):
    fmap = {f.name.lower(): f.name for f in arcpy.ListFields(fc)}
    for n in names:
        if n.lower() in fmap: return fmap[n.lower()]
    return None

def get_vals(fc, class_field, metric_field, cls, positive_only=False, logify=True):
    vals=[]
    with arcpy.da.SearchCursor(fc, [class_field, metric_field]) as cur:
        for c, v in cur:
            if c != cls: continue
            if v is None: continue
            try:
                fv = float(v)
            except Exception:
                continue
            if positive_only and fv <= 0: continue
            vals.append(fv)
    arr = np.array(vals, float)
    if USE_LOG_METRICS and logify:
        arr = np.log10(arr + 1e-12)
    return arr

def main():
    if arcpy.CheckExtension("Spatial") != "Available":
        raise RuntimeError("Spatial Analyst license not available.")
    arcpy.CheckOutExtension("Spatial")

    # Determine OUT_DIR
    global OUT_DIR
    if OUT_DIR is None:
        if ENRICHED_FC and arcpy.Exists(ENRICHED_FC):
            OUT_DIR = os.path.dirname(arcpy.Describe(ENRICHED_FC).catalogPath)
        elif CLUMP_CSV and os.path.exists(CLUMP_CSV):
            OUT_DIR = os.path.dirname(CLUMP_CSV)
        else:
            OUT_DIR = os.getcwd()
    log(f"Output directory: {OUT_DIR}")

    # Build enriched feature source
    if ENRICHED_FC and arcpy.Exists(ENRICHED_FC):
        fc = ENRICHED_FC
        log("Using provided enriched feature class.")
    else:
        # join CSV to clumps FC in memory
        log("Building in-memory enriched layer from clumps + CSV...")
        csv_tbl = import_csv_to_memory(CLUMP_CSV, out_name="clump_csv")
        lyr = arcpy.management.MakeFeatureLayer(CLUMPS_FC, "clumps_lyr").getOutput(0)
        arcpy.management.AddJoin(lyr, CLUMP_FC_ID_FIELD, csv_tbl, CLUMP_CSV_ID_FIELD, "KEEP_ALL")
        # Copy to in_memory to freeze join prefixes
        fc = arcpy.management.CopyFeatures(lyr, os.path.join("in_memory", "clumps_enriched")).getOutput(0)
        arcpy.management.RemoveJoin(lyr)

    # Fields
    class_f = CLASS_FIELD_NAME
    area_f  = pick_field(fc, "Area_m2")
    ero_f   = pick_field(fc, "Ero_m3", "Erosion_m3")
    dep_f   = pick_field(fc, "Dep_m3", "Deposition_m3")
    if not all([class_f, area_f, ero_f, dep_f]):
        raise RuntimeError("Missing required fields on enriched FC (need class3, Area_m2, Ero_m3/Erosion_m3, Dep_m3/Deposition_m3).")

    # Exposure areas (km²) by class via AOI/Mines/River + DoD mask
    log("Computing exposure areas (km²) limited to valid DoD cells...")
    out_ws = arcpy.env.scratchGDB
    onmine, offlarge, offhill = build_masks(AOI_FC, MINES_FC, RIVER_FC, out_ws)
    areas_km2 = {
        "OnMine":   area_km2_in_valid(onmine, DOD_RASTER),
        "OffLarge": area_km2_in_valid(offlarge, DOD_RASTER),
        "OffHill":  area_km2_in_valid(offhill, DOD_RASTER),
    }
    log(f"Areas (km²): {areas_km2}")

    # ----- Pull vectors per class -----
    def v(metric, cls, pos_only=False, logify=True):
        return get_vals(fc, class_f, metric, cls, positive_only=pos_only, logify=logify)

    # Metrics to analyze (per-clump distributions)
    metrics_spec = [
        (area_f, False, True,  "Area (m^2)"),
        (ero_f,  True,  True,  "Erosion volume (m^3)"),
        (dep_f,  True,  True,  "Deposition volume (m^3)"),
    ]
    pairs = [("OnMine","OffLarge"),("OnMine","OffHill"),("OffLarge","OffHill")]

    # ----- Run KW + pairwise MWU/δ/perm/boot for each per-clump metric -----
    all_pairwise_rows=[]
    for metric, pos_only, logify, label in metrics_spec:
        gvals = [v(metric, c, pos_only=pos_only, logify=logify) for c in CLASSES]
        H, p = kw_test(gvals)
        # KW output
        kw_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}_{label.split()[0].lower()}_kw.csv")
        with open(kw_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric","H","p"])
            w.writerow([label, H, p])
        # Pairwise (MWU + δ + perm + bootstrap for δ and median difference)
        rows=[]
        for (g1, g2) in pairs:
            x = v(metric, g1, pos_only=pos_only, logify=logify)
            y = v(metric, g2, pos_only=pos_only, logify=logify)
            # MWU
            U, p_mwu = mwu_test(x, y)
            # Cliff's delta + perm p + bootstrap CI
            delta_obs, p_perm = perm_pvalue_delta(x, y, B=PERM_N)
            b = bootstrap_delta(x, y, B=BOOT_N, noise_frac=NOISE_FRAC)
            rows.append({
                "metric": label, "group1": g1, "group2": g2,
                "U": U, "p_mwu": p_mwu,
                "delta_obs": delta_obs, "A_effect": A_from_delta(delta_obs),
                "p_perm_delta": p_perm,
                "boot_delta_mean": b["delta_mean"],
                "boot_delta_ci_lo": b["delta_ci_lo"],
                "boot_delta_ci_hi": b["delta_ci_hi"],
                "boot_med_diff_mean": b["median_diff_mean"],
                "boot_med_diff_ci_lo": b["median_diff_ci_lo"],
                "boot_med_diff_ci_hi": b["median_diff_ci_hi"],
            })
        # FDR over the three MWU p-values for this metric
        passed = bh_fdr([r["p_mwu"] for r in rows], alpha=0.05)
        for k, ok in enumerate(passed): rows[k]["p_mwu_fdr05_pass"] = bool(ok)

        pair_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}_{label.split()[0].lower()}_pairwise.csv")
        with open(pair_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # ----- Class totals & intensities (+ perm / bootstraps) -----
    # Raw (not log) values for sums/intensities
    E = {c: v(ero_f, c, pos_only=True,  logify=False) for c in CLASSES}
    D = {c: v(dep_f, c, pos_only=True,  logify=False) for c in CLASSES}

    # Summary table
    sum_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}_class_totals_and_intensity.csv")
    with open(sum_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class","area_km2","n_clumps_any","total_erosion_m3","total_deposition_m3",
                    "intensity_erosion_m3_per_km2","intensity_deposition_m3_per_km2"])
        for cls in CLASSES:
            tot_ero = float(np.nansum(E[cls])); tot_dep = float(np.nansum(D[cls]))
            inten_ero = tot_ero/(areas_km2[cls]+1e-12); inten_dep = tot_dep/(areas_km2[cls]+1e-12)
            n_any = int(np.isfinite(E[cls]).sum() + np.isfinite(D[cls]).sum())
            w.writerow([cls, areas_km2[cls], n_any, tot_ero, tot_dep, inten_ero, inten_dep])

    # ----- Per-class intensity CIs (nonparametric smoothed bootstrap) -----
    rows_E = bootstrap_intensity_per_class(E, areas_km2, metric_label="erosion_m3",
                                           B=BOOT_N, noise_frac=NOISE_FRAC)
    rows_D = bootstrap_intensity_per_class(D, areas_km2, metric_label="deposition_m3",
                                           B=BOOT_N, noise_frac=NOISE_FRAC)
    ci_rows = rows_E + rows_D

    out_ci_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}_class_intensity_bootstrap_ci.csv")
    with open(out_ci_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric","class","area_km2","n_clumps_pos",
                                          "obs_intensity_m3_per_km2",
                                          "boot_mean","boot_median","boot_ci_lo","boot_ci_hi","boot_sd"])
        w.writeheader()
        w.writerows(ci_rows)
    log(" - " + out_ci_csv)

    def run_suite(vals, label, kind):
        rows=[]
        for g1, g2 in pairs:
            r = perm_boot_classdiff(vals[g1], vals[g2],
                                    areas_km2[g1], areas_km2[g2],
                                    Bp=PERM_N, Bb=BOOT_N, noise_frac=NOISE_FRAC, kind=kind)
            rows.append({
                "metric": label, "contrast_kind": kind,
                "group1": g1, "group2": g2,
                "area_km2_g1": areas_km2[g1], "area_km2_g2": areas_km2[g2],
                "n_g1": int(np.isfinite(vals[g1]).sum()), "n_g2": int(np.isfinite(vals[g2]).sum()),
                "obs_diff_g2_minus_g1": r["obs"],
                "perm_p_two_sided": r["p_perm"],
                "boot_mean_diff": r["boot_mean"],
                "boot_ci_lo": r["boot_lo"],
                "boot_ci_hi": r["boot_hi"],
                "boot_prop_same_sign_as_obs": r["boot_prop_same_sign"],
            })
        return rows

    rows_out = []
    rows_out += run_suite(E, "erosion_m3",    kind="intensity")
    rows_out += run_suite(D, "deposition_m3", kind="intensity")
    rows_out += run_suite(E, "erosion_m3",    kind="total")
    rows_out += run_suite(D, "deposition_m3", kind="total")

    pair2_csv = os.path.join(OUT_DIR, f"{OUT_PREFIX}_pairwise_intensity_and_totals_perm_boot.csv")
    with open(pair2_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)

    log("Stats outputs:")
    for metric, *_ in metrics_spec:
        log(" - " + os.path.join(OUT_DIR, f"{OUT_PREFIX}_{metric}_kw.csv"))
        log(" - " + os.path.join(OUT_DIR, f"{OUT_PREFIX}_{metric}_pairwise.csv"))
    log(" - " + sum_csv)
    log(" - " + pair2_csv)
    log("Done.")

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
