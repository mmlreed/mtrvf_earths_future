
# Ingest clump polygons (erosion/deposition), query DoD raster, export per-clump CSV.

# --- CONFIG ------------------------------------------------------------------
clumps_fc  = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_erosion_features_30_columns.shp"          # polygon shapefile (erosion/dep clumps)
dod_raster = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_phase2_1_diff.tif"             # difference-of-DEMs raster (Z in meters)
out_csv    = r"Z:\lidar_dod_working\kentucky\rowdy\rowdy_dod_clump_stats.csv"     # output CSV
zone_field = "Id"                                   # optional; None → fallback to OID
# -----------------------------------------------------------------------------


import os, csv, arcpy
from arcpy.sa import Raster, Con, Abs, ZonalStatisticsAsTable

arcpy.env.overwriteOutput = True

def meters_per_unit(spref):
    try:
        v = float(getattr(spref, "metersPerUnit", 1.0))
        return v if v > 0 else 1.0
    except Exception:
        return 1.0

def raster_cellsize_xy(ras):
    """Robust cell size fetch that works for most rasters."""
    d = arcpy.Describe(ras)
    try:
        return float(d.meanCellWidth), float(d.meanCellHeight)
    except Exception:
        x = float(arcpy.management.GetRasterProperties(ras, "CELLSIZEX").getOutput(0))
        y = float(arcpy.management.GetRasterProperties(ras, "CELLSIZEY").getOutput(0))
        return x, y

def table_to_dicts(ztab, key_field):
    """Read ZonalStatisticsAsTable → {key: sum}, {key: count} (count may be absent)."""
    flds = [f.name for f in arcpy.ListFields(ztab)]
    sum_field = "SUM" if "SUM" in flds else next((n for n in flds if n.upper().startswith("SUM")), None)
    cnt_field = "COUNT" if "COUNT" in flds else None
    sums, cnts = {}, {}
    with arcpy.da.SearchCursor(ztab, [key_field] + ([sum_field] if sum_field else []) + ([cnt_field] if cnt_field else [])) as cur:
        for row in cur:
            zid = row[0]
            sums[zid] = float(row[1]) if sum_field else 0.0
            if cnt_field:
                cnts[zid] = int(row[2]) if row[2] is not None else 0
    return sums, cnts

def main():
    # --- Inputs & environment -------------------------------------------------
    if not arcpy.CheckExtension("Spatial") == "Available":
        raise RuntimeError("Spatial Analyst license not available.")
    arcpy.CheckOutExtension("Spatial")

    # snap/cellsize/extent/mask to DoD so zones only consider valid DoD cells
    arcpy.env.snapRaster = dod_raster
    arcpy.env.cellSize   = dod_raster
    arcpy.env.extent     = dod_raster
    arcpy.env.mask       = dod_raster

    fc_desc = arcpy.Describe(clumps_fc)
    fields_set = {f.name for f in arcpy.ListFields(clumps_fc)}
    zid = zone_field if zone_field and zone_field in fields_set else fc_desc.OIDFieldName
    if zid != zone_field:
        arcpy.AddWarning(f"zone_field '{zone_field}' not found; using OID field '{zid}'.")

    # --- Unit handling --------------------------------------------------------
    # XY units may be feet (State Plane); DoD Z is meters. Convert appropriately.
    fc_mpu  = meters_per_unit(fc_desc.spatialReference)
    r_desc  = arcpy.Describe(dod_raster)
    ras_mpu = meters_per_unit(r_desc.spatialReference)
    csx, csy = raster_cellsize_xy(dod_raster)
    cell_area_m2 = (csx * ras_mpu) * (csy * ras_mpu)  # cell area in m²
    arcpy.AddMessage(f"DoD cell area (m²): {cell_area_m2:.6f}")

    # --- Build sign-separated rasters in-memory ------------------------------
    dod = Raster(dod_raster)
    ero_mag = Con(dod < 0, Abs(dod))   # meters
    dep_mag = Con(dod > 0, dod)        # meters

    # --- Zonal stats (per clump): SUM(m) and COUNT ---------------------------
    wrk = arcpy.env.scratchGDB or "in_memory"
    ztab_ero = os.path.join(wrk, "ztab_ero")
    ztab_dep = os.path.join(wrk, "ztab_dep")
    for t in (ztab_ero, ztab_dep):
        if arcpy.Exists(t):
            arcpy.management.Delete(t)

    ZonalStatisticsAsTable(clumps_fc, zid, ero_mag, ztab_ero, "DATA", "SUM")
    ZonalStatisticsAsTable(clumps_fc, zid, dep_mag, ztab_dep, "DATA", "SUM")

    ero_sum_m, ero_cnt = table_to_dicts(ztab_ero, zid)
    dep_sum_m, dep_cnt = table_to_dicts(ztab_dep, zid)

    # --- Iterate clumps and write CSV ----------------------------------------
    want = [zid, "Area_m2", "Ero_NPix", "Dep_NPix", "Ero_Sum_m", "Dep_Sum_m", "Ero_m3", "Dep_m3"]
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(want)

        with arcpy.da.SearchCursor(clumps_fc, [zid, "SHAPE@AREA"]) as cur:
            for zid_val, area_u2 in cur:
                area_m2   = (area_u2 or 0.0) * (fc_mpu ** 2)  # polygon area in m²
                esum_m    = float(ero_sum_m.get(zid_val, 0.0))  # meters (sum of |DoD| where DoD<0)
                dsum_m    = float(dep_sum_m.get(zid_val, 0.0))  # meters (sum of DoD where DoD>0)
                enpix     = int(ero_cnt.get(zid_val, 0))
                dnpix     = int(dep_cnt.get(zid_val, 0))
                ero_m3    = esum_m * cell_area_m2              # m³
                dep_m3    = dsum_m * cell_area_m2              # m³
                w.writerow([zid_val, area_m2, enpix, dnpix, esum_m, dsum_m, ero_m3, dep_m3])

    arcpy.AddMessage(f"CSV written: {out_csv}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        arcpy.AddError(f"{e.__class__.__name__}: {e}")
        arcpy.AddError(traceback.format_exc())
        raise
