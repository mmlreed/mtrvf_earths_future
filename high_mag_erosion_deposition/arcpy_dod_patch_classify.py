# arcpy_dod_clump_analysis_better_FIX2.py
# Classify clump polygons (OnMine / OffLarge / OffHill), compute exposure areas
# that exclude DoD NoData, and export density/intensity summaries. Also produces
# an enriched feature class with class labels and joined per-clump metrics.

# ------------------------------ CONFIG ---------------------------------------
CLUMPS_FC          = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_erosion_features_30_columns.shp"
CLUMP_FC_ID_FIELD  = "Id"             # field on clumps used to join CSV metrics
CLUMP_CSV          = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_dod_clump_stats.csv"
CLUMP_CSV_ID_FIELD = "Id"             # ID column in the CSV that matches the clumps

AOI_FC   = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_split_30_columns.shp"                         # whole study extent
MINES_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_mines_pericak_30_columns_with_adds_buffer_100m_erased.shp"          # mined area mask
RIVER_FC = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_NHDPlus_flowlines_4th_order_buffer_50m_30_columns.shp"           # large-river buffer mask

DOD_RASTER = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase2_1_diff.tif"  # DoD; values are meters

OUT_GDB    = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy.gdb"
OUT_PREFIX = "clumps_stats" 

# If clumps already have class labels, reuse them; otherwise build class3 here.
USE_EXISTING_CLASS_FIELD = True
CLASS_FIELD_NAME         = "class3"   # expected values: OnMine / OffLarge / OffHill
# -----------------------------------------------------------------------------

import os, csv, traceback
import arcpy
from arcpy.sa import Raster, Con, IsNull, ZonalStatisticsAsTable

arcpy.env.overwriteOutput = True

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

def meters_per_unit(spref):
    try:
        v = float(getattr(spref, "metersPerUnit", 1.0))
        return v if v > 0 else 1.0
    except Exception:
        return 1.0

def area_km2_in_valid(fc, dod_path):
    """
    Area (km²) of 'fc' that overlaps valid (non-NoData) cells of DoD.
    Uses ZonalStatisticsAsTable over a 0/1 mask → robust (no RAT required).
    """
    arcpy.env.snapRaster = dod_path
    arcpy.env.cellSize   = dod_path
    arcpy.env.extent     = dod_path

    # 1 where DoD has data, 0 where NoData
    valid = Con(IsNull(Raster(dod_path)), 0, 1)

    # dissolve the zone and compute SUM(valid) per zone
    z_fc  = arcpy.management.Dissolve(fc, arcpy.CreateUniqueName("zone", "in_memory")).getOutput(0)
    oid   = arcpy.Describe(z_fc).OIDFieldName
    ztab  = arcpy.CreateUniqueName("zs", arcpy.env.scratchGDB)
    if arcpy.Exists(ztab): arcpy.management.Delete(ztab)
    ZonalStatisticsAsTable(z_fc, oid, valid, ztab, "DATA", "SUM")  # SUM of 1's = #valid cells

    n_valid = 0.0
    with arcpy.da.SearchCursor(ztab, ["SUM"]) as cur:
        for (s,) in cur:
            n_valid += (s or 0.0)

    # convert cell count → km² using DoD cell size & XY→meters
    csx = float(arcpy.management.GetRasterProperties(dod_path, "CELLSIZEX").getOutput(0))
    csy = float(arcpy.management.GetRasterProperties(dod_path, "CELLSIZEY").getOutput(0))
    r_mpu = meters_per_unit(arcpy.Describe(dod_path).spatialReference)
    cell_area_m2 = (csx * r_mpu) * (csy * r_mpu)
    return (n_valid * cell_area_m2) / 1e6  # km²

def import_csv_to_memory(csv_path, out_name="clump_csv"):
    """CSV → in_memory table with a robust fallback path."""
    mem = os.path.join("in_memory", out_name)
    if arcpy.Exists(mem):
        arcpy.management.Delete(mem)
    try:
        tbl = arcpy.conversion.TableToTable(csv_path, "in_memory", out_name).getOutput(0)
    except Exception:
        tbl = arcpy.management.CopyRows(csv_path, mem).getOutput(0)
    return tbl

def copy_and_join_metrics(clumps_fc, csv_tbl, fc_id_field, csv_id_field, out_gdb, out_name):
    """Copy clumps to GDB and join metrics from CSV by ID."""
    ensure_gdb(out_gdb)
    out_fc = os.path.join(out_gdb, out_name)
    if arcpy.Exists(out_fc):
        arcpy.management.Delete(out_fc)
    out_fc = arcpy.management.CopyFeatures(clumps_fc, out_fc).getOutput(0)
    # Validate join fields
    fc_fields = {f.name for f in arcpy.ListFields(out_fc)}
    if fc_id_field not in fc_fields:
        raise RuntimeError(f"Join field '{fc_id_field}' not found on {out_fc}.")
    csv_fields = {f.name for f in arcpy.ListFields(csv_tbl)}
    if csv_id_field not in csv_fields:
        raise RuntimeError(f"Join field '{csv_id_field}' not found in CSV table.")
    arcpy.management.JoinField(out_fc, fc_id_field, csv_tbl, csv_id_field)
    return out_fc

def build_masks(aoi_fc, mines_fc, river_fc, out_gdb, prefix):
    """Return three mask Fcs (OnMine / OffLarge / OffHill) clipped to AOI.
       Uses safe temp outputs; never dissolves in-place.
    """
    ensure_gdb(out_gdb)
    onmine = os.path.join(out_gdb, f"{prefix}_onmine")
    offlr  = os.path.join(out_gdb, f"{prefix}_offlarge")
    offhl  = os.path.join(out_gdb, f"{prefix}_offhill")
    for p in (onmine, offlr, offhl):
        if arcpy.Exists(p): arcpy.management.Delete(p)

    # OnMine = AOI ∩ MINES
    arcpy.analysis.Intersect([aoi_fc, mines_fc], onmine, "ALL")

    # OffLarge = (AOI ∩ RIVER) \ OnMine
    riv_aoi   = os.path.join(out_gdb, f"{prefix}_riv_aoi")
    offlr_tmp = os.path.join(out_gdb, f"{prefix}_offlarge_tmp")
    for p in (riv_aoi, offlr_tmp):
        if arcpy.Exists(p): arcpy.management.Delete(p)
    arcpy.analysis.Intersect([aoi_fc, river_fc], riv_aoi, "ALL")
    arcpy.analysis.Erase(riv_aoi, onmine, offlr_tmp)
    arcpy.management.Dissolve(offlr_tmp, offlr, multi_part="SINGLE_PART")

    # OffHill = AOI \ (OnMine ∪ OffLarge)  → do this with MERGE→DISSOLVE (safer than Union)
    merge_ml  = os.path.join(out_gdb, f"{prefix}_mine_large_merge")
    union_ml  = os.path.join(out_gdb, f"{prefix}_mine_large_union")
    offhl_tmp = os.path.join(out_gdb, f"{prefix}_offhill_tmp")
    for p in (merge_ml, union_ml, offhl_tmp):
        if arcpy.Exists(p): arcpy.management.Delete(p)
    arcpy.management.Merge([onmine, offlr], merge_ml)
    arcpy.management.Dissolve(merge_ml, union_ml, multi_part="SINGLE_PART")
    arcpy.analysis.Erase(aoi_fc, union_ml, offhl_tmp)
    arcpy.management.Dissolve(offhl_tmp, offhl, multi_part="SINGLE_PART")

    return onmine, offlr, offhl

# ------------------------------ main -----------------------------------------
def main():
    if arcpy.CheckExtension("Spatial") != "Available":
        raise RuntimeError("Spatial Analyst license not available.")
    arcpy.CheckOutExtension("Spatial")

    # Align processing to DoD footprint
    arcpy.env.snapRaster = DOD_RASTER
    arcpy.env.cellSize   = DOD_RASTER
    arcpy.env.extent     = DOD_RASTER
    arcpy.env.mask       = DOD_RASTER

    # Bring in metrics CSV and copy+join to clumps
    log("Importing CSV and joining metrics...")
    csv_tbl = import_csv_to_memory(CLUMP_CSV, "clump_csv")
    enriched_fc = copy_and_join_metrics(CLUMPS_FC, csv_tbl, CLUMP_FC_ID_FIELD,
                                        CLUMP_CSV_ID_FIELD, OUT_GDB, f"{OUT_PREFIX}_enriched")
    log(f"Enriched clumps: {enriched_fc}")

    # Reuse or build class labels
    fields = {f.name for f in arcpy.ListFields(enriched_fc)}
    reuse = USE_EXISTING_CLASS_FIELD and (CLASS_FIELD_NAME in fields)
    if reuse:
        CLASS_FIELD = CLASS_FIELD_NAME
        log(f"Reusing existing class field: {CLASS_FIELD}")
    else:
        CLASS_FIELD = CLASS_FIELD_NAME
        if CLASS_FIELD not in fields:
            arcpy.management.AddField(enriched_fc, CLASS_FIELD, "TEXT", field_length=16)
        log("Building masks and assigning class labels...")
        onmine, offlarge, offhill = build_masks(AOI_FC, MINES_FC, RIVER_FC, OUT_GDB, OUT_PREFIX)

        # Make a feature layer and keep the layer object
        if arcpy.Exists("clumps_lyr"):
            arcpy.management.Delete("clumps_lyr")
        lyr = arcpy.management.MakeFeatureLayer(enriched_fc, "clumps_lyr").getOutput(0)

        # Default everything to OffHill (valid where clause)
        arcpy.management.SelectLayerByAttribute(lyr, "NEW_SELECTION", "1=1")
        arcpy.management.CalculateField(lyr, CLASS_FIELD, '"OffHill"', "PYTHON3")

        # OnMine
        arcpy.management.SelectLayerByLocation(lyr, "INTERSECT", onmine, selection_type="NEW_SELECTION")
        arcpy.management.CalculateField(lyr, CLASS_FIELD, '"OnMine"', "PYTHON3")

        # OffLarge (but not OnMine)
        arcpy.management.SelectLayerByLocation(lyr, "INTERSECT", offlarge, selection_type="NEW_SELECTION")
        arcpy.management.SelectLayerByAttribute(lyr, "REMOVE_FROM_SELECTION", f"{CLASS_FIELD} = 'OnMine'")
        arcpy.management.CalculateField(lyr, CLASS_FIELD, '"OffLarge"', "PYTHON3")

        arcpy.management.SelectLayerByAttribute(lyr, "CLEAR_SELECTION")
        log("Class labels populated into field: " + CLASS_FIELD)

    # Exposure areas (km²) limited to valid DoD
    log("Computing exposure areas (km²) over valid DoD cells...")
    onmine, offlarge, offhill = build_masks(AOI_FC, MINES_FC, RIVER_FC, OUT_GDB, OUT_PREFIX)
    areas_km2 = {
        "OnMine":   area_km2_in_valid(onmine,   DOD_RASTER),
        "OffLarge": area_km2_in_valid(offlarge, DOD_RASTER),
        "OffHill":  area_km2_in_valid(offhill,  DOD_RASTER),
    }
    log(f"Areas (km²): {areas_km2}")

    # Summarize per class: counts, sums (Ero_m3/Dep_m3), densities/intensities
    fldmap = {f.name.lower(): f.name for f in arcpy.ListFields(enriched_fc)}
    def pick(*names):
        for n in names:
            if n.lower() in fldmap: return fldmap[n.lower()]
        return None

    f_class  = CLASS_FIELD
    f_ero_m3 = pick("Ero_m3", "Erosion_m3")
    f_dep_m3 = pick("Dep_m3", "Deposition_m3")

    stats = {k: {"count": 0, "Ero_m3": 0.0, "Dep_m3": 0.0} for k in ("OnMine","OffLarge","OffHill")}
    with arcpy.da.SearchCursor(enriched_fc, [f_class, f_ero_m3, f_dep_m3]) as cur:
        for cls, e, d in cur:
            if cls not in stats: continue
            stats[cls]["count"] += 1
            stats[cls]["Ero_m3"] += float(e or 0.0)
            stats[cls]["Dep_m3"] += float(d or 0.0)

    rows = []
    for cls, s in stats.items():
        area = areas_km2.get(cls, 0.0) or 1e-9  # avoid div-by-zero
        rows.append({
            "Class": cls,
            "Area_km2": area,
            "N_clumps": s["count"],
            "Ero_m3": s["Ero_m3"],
            "Dep_m3": s["Dep_m3"],
            "Density_clumps_per_km2": s["count"] / area,
            "Intensity_Ero_m3_per_km2": s["Ero_m3"] / area,
            "Intensity_Dep_m3_per_km2": s["Dep_m3"] / area,
        })

    # Write summary CSV
    out_dir = os.path.dirname(CLUMP_CSV) or os.getcwd()
    ensure_gdb(OUT_GDB)
    exp_csv = os.path.join(out_dir, f"{OUT_PREFIX}_exposure_density_intensity.csv")
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    log("Wrote: " + exp_csv)
    log("Enriched clumps feature class: " + enriched_fc)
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
