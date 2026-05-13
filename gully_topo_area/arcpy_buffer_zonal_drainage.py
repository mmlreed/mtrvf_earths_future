# ==================== CONFIG (EDIT) ====================
points_fc   = "Z:/lidar_dod_working/kentucky/jamboree/jamboree_gullies_final.shp" 
id_field    = "EID"   # if not unique, a temp 'uid' will be created and used
spi_rasters = [
    "Y:\kentucky_topo_derivs/jamboree/jam_phase1_drainage_area_fd8.tif",
    "Y:\kentucky_topo_derivs/jamboree/jam_phase2_drainage_area_fd8.tif",
    "Y:\kentucky_topo_derivs/jamboree/jam_phase3_drainage_area_fd8.tif",
]
buffer_feet = [10, 20, 30]            # radii in feet (any order)
out_dir     = "Y:/kentucky_gully_stats/jamboree/Drainage_area_fd8"     # CSVs will be written here
raster_band = 1                  # 1 for single-band TIFFs
# ======================================================

import arcpy, os, csv
arcpy.CheckOutExtension("Spatial")
arcpy.env.overwriteOutput = True
os.makedirs(out_dir, exist_ok=True)
scratch = arcpy.env.scratchGDB

# -------- helpers --------
def safe_name(path, maxlen=30):
    b = os.path.splitext(os.path.basename(path))[0]
    return "".join(ch if ch.isalnum() or ch=="_" else "_" for ch in b)[:maxlen].lower()

def band_path(ras, band_index):
    return ras if (band_index in (None, 1)) else os.path.join(ras, f"Band_{band_index}")

def fields_map(fc):
    """Return {lower_name: (true_name, type)} for fields in fc."""
    m = {}
    for f in arcpy.ListFields(fc):
        m[f.name.lower()] = (f.name, f.type)
    return m

def make_unique_field_name(fc, base, ftype):
    """Return a field name that doesn't exist (case-insensitive)."""
    existing = set(n for n, _t in fields_map(fc).values())
    name = base
    i = 1
    while name in existing or name.upper() in existing or name.lower() in existing:
        name = f"{base}_{i}"
        i += 1
    arcpy.AddField_management(fc, name, ftype)
    return name

def ensure_unique_id(fc, preferred_field):
    """
    Return a stable unique ID field name on fc.
    If preferred exists & values are unique, use it; else create LONG uid_auto from OID.
    """
    fmap = fields_map(fc)
    pf = preferred_field.lower()
    if pf in fmap:
        true_name, _typ = fmap[pf]
        seen = set(); ok = True
        with arcpy.da.SearchCursor(fc, [true_name]) as cur:
            for (v,) in cur:
                if v is None or v in seen:
                    ok = False; break
                seen.add(v)
        if ok:
            return true_name

    # create uid_auto from OID
    uid = make_unique_field_name(fc, "uid_auto", "LONG")
    oid = arcpy.Describe(fc).OIDFieldName
    with arcpy.da.UpdateCursor(fc, [uid, oid]) as ucur:
        for row in ucur:
            row[0] = row[1]
            ucur.updateRow(row)
    return uid

def make_buffer(fc, feet):
    out_fc = arcpy.CreateUniqueName(f"buf_{feet}ft", scratch)
    arcpy.Buffer_analysis(fc, out_fc, f"{feet} Feet", dissolve_option="NONE")
    return out_fc

def ensure_text_zone_field(buf_fc, source_id_field):
    """Create a unique TEXT zone field and copy the source ID into it."""
    zname = make_unique_field_name(buf_fc, "uidtxt_auto", "TEXT")
    with arcpy.da.UpdateCursor(buf_fc, [zname, source_id_field]) as ucur:
        for row in ucur:
            row[0] = str(row[1])
            ucur.updateRow(row)
    return zname

def zs_table(zones_fc, zone_field, raster, stat):
    out_tab = arcpy.CreateUniqueName(f"zs_{stat}_{safe_name(raster)}", scratch)
    arcpy.sa.ZonalStatisticsAsTable(
        in_zone_data=zones_fc,
        zone_field=zone_field,
        in_value_raster=raster,
        out_table=out_tab,
        ignore_nodata="DATA",
        statistics_type=stat
    )
    return out_tab

def table_to_dict(table, key_field, val_field):
    d = {}
    with arcpy.da.SearchCursor(table, [key_field, val_field]) as cur:
        for k, v in cur: d[k] = v
    return d

# -------- pipeline --------
if not arcpy.Exists(points_fc):
    raise RuntimeError(f"Points not found: {points_fc}")

# working copy in scratch (fresh each run)
pts_work = arcpy.CreateUniqueName("pts", scratch)
arcpy.management.CopyFeatures(points_fc, pts_work)

# stable unique ID on points (reuse UID if unique; else create uid_auto)
uid_on_points = ensure_unique_id(pts_work, id_field)

# buffers (and unique TEXT zone field on each)
buffers = []  # (label, buffer_fc, zone_text_field)
for ft in buffer_feet:
    bfc = make_buffer(pts_work, ft)
    ztxt = ensure_text_zone_field(bfc, uid_on_points)
    buffers.append((f"{ft}ft", bfc, ztxt))
print("Buffers:", [b[0] for b in buffers])

# row keys from first buffer (text)
row_ids = []
with arcpy.da.SearchCursor(buffers[0][1], [buffers[0][2]]) as cur:
    for (k,) in cur: row_ids.append(k)
row_ids.sort()
print("Row count:", len(row_ids))

# stats & CSVs
stat_specs = [("MEAN","MEAN"), ("MEDIAN","MEDIAN"), ("MAXIMUM","MAX")]
for ras in spi_rasters:
    if not arcpy.Exists(ras):
        raise RuntimeError(f"Raster not found: {ras}")
    ras_use = band_path(ras, raster_band)
    tag = safe_name(ras)

    for stat_arg, out_field in stat_specs:
        per_buf = []  # [(label, {id_txt:value}), ...]
        for lab, bfc, ztxt in buffers:
            tab = zs_table(bfc, ztxt, ras_use, stat_arg)
            per_buf.append((lab, table_to_dict(tab, ztxt, out_field)))

        out_csv = os.path.join(out_dir, f"{tag}_{stat_arg.lower()}.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id"] + [f"{stat_arg.lower()}_{lab}" for lab,_ in per_buf])
            for k in row_ids:
                row = [k]
                for lab, dct in per_buf:
                    v = dct.get(k)
                    row.append("" if v is None else f"{float(v):.6f}")
                w.writerow(row)
        print("Wrote", out_csv)

print("Done.")
