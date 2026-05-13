# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 10:39:38 2025

@author: miles
"""
# Join permit number to erosional feature points for permit scraping
import arcpy, os, math

# ─── EDIT THESE ───────────────────────────────────────────────
points_fc   = r"Z:\lidar_dod_working\kentucky\napier_erosion_pts.shp"          # erosional points
polys_fc    = r"Z:\lidar_dod_working\kentucky\Ky_Permitted_Mine_Boundaries\Ky_Permitted_Mine_Boundaries.shp"       # polygons with field "PermitNo"
PERMIT_FIELD = "PermitNo"                                # exact field name on polygons
out_fc      = r"Z:\lidar_dod_working\kentucky\napier\napier_erosion_pts_with_permits_round2.shp"

# distance cap for the nearest step (used only to limit search work; not needed for correctness)
NEAR_SEARCH_RADIUS = "1000 Meters"                     # big enough to always find a nearest
# ─────────────────────────────────────────────────────────────

PERMITS_FIELD   = "PERMITS"
NEARDIST_FIELD  = "NEAR_DIST"
MATCHMODE_FIELD = "MATCH_MODE"
JOINID_FIELD    = "PT_JOIN_ID"      # stable id on work copy
EPS = 1e-6

arcpy.env.overwriteOutput = True
arcpy.env.qualifiedFieldNames = False
arcpy.env.addOutputsToMap = False

def ensure_scratch_gdb(base_path):
    scratch = arcpy.env.scratchGDB
    if not scratch or not arcpy.Exists(scratch):
        parent = os.path.dirname(base_path) if base_path.lower().endswith(".gdb") else os.path.dirname(os.path.dirname(base_path))
        if not parent: parent = os.getcwd()
        scratch = os.path.join(parent, "scratch_auto.gdb")
        if not arcpy.Exists(scratch):
            arcpy.management.CreateFileGDB(parent, "scratch_auto.gdb")
    return scratch

def ensure_field(fc, name, ftype, length=None):
    names = {f.name for f in arcpy.ListFields(fc)}
    if name in names:
        try: arcpy.management.DeleteField(fc, name)
        except: pass
    if ftype == "TEXT":
        arcpy.management.AddField(fc, name, ftype, field_length=length or 255)
    else:
        arcpy.management.AddField(fc, name, ftype)

# 0) setup scratch + work copy of points (stable OIDs)
scratch = ensure_scratch_gdb(out_fc)
work_pts = arcpy.CreateUniqueName("pts_work", scratch)
arcpy.management.CopyFeatures(points_fc, work_pts)

# add output fields on work copy
ensure_field(work_pts, JOINID_FIELD,   "LONG")
ensure_field(work_pts, PERMITS_FIELD,  "TEXT", 512)
ensure_field(work_pts, NEARDIST_FIELD, "DOUBLE")
ensure_field(work_pts, MATCHMODE_FIELD,"TEXT", 20)

pt_oid = arcpy.Describe(work_pts).OIDFieldName
with arcpy.da.UpdateCursor(work_pts, [pt_oid, JOINID_FIELD]) as u:
    for oid, _ in u:
        u.updateRow([oid, oid])

# 1) INSIDE step: spatial join (points within polygons). Collect ALL PermitNo per point.
sj_inside = arcpy.CreateUniqueName("sj_inside", scratch)
arcpy.analysis.SpatialJoin(
    target_features=work_pts,
    join_features=polys_fc,
    out_feature_class=sj_inside,
    join_operation="JOIN_ONE_TO_MANY",
    join_type="KEEP_ALL",
    match_option="INTERSECT"   # for points, INTERSECT == WITHIN (inside)
)

# find the PermitNo field name as it appears on the join result (handles _1 suffixes)
permit_field_in_sj = None
cands = [f.name for f in arcpy.ListFields(sj_inside)
         if f.type in ("String","Integer","SmallInteger") and f.name.lower().startswith(PERMIT_FIELD.lower())]
if cands:
    permit_field_in_sj = cands[0]
else:
    # fallback: any field containing 'permit' in name
    cands = [f.name for f in arcpy.ListFields(sj_inside)
             if f.type in ("String","Integer","SmallInteger") and "permit" in f.name.lower()]
    permit_field_in_sj = cands[0] if cands else None
if not permit_field_in_sj:
    raise RuntimeError("Permit field not found on Spatial Join output; check PERMIT_FIELD.")

inside_permits = {}  # TARGET_FID -> set of PermitNo
with arcpy.da.SearchCursor(sj_inside, ["TARGET_FID", permit_field_in_sj]) as cur:
    for tid, p in cur:
        if p not in (None, ""):
            inside_permits.setdefault(tid, set()).add(str(p).strip())

# write 'inside' matches
updated_inside = 0
with arcpy.da.UpdateCursor(work_pts, [pt_oid, PERMITS_FIELD, NEARDIST_FIELD, MATCHMODE_FIELD]) as u:
    for oid, perms, d, mode in u:
        S = inside_permits.get(oid)
        if S:
            u.updateRow([oid, ",".join(sorted(S)), 0.0, "inside"])
            updated_inside += 1

# 2) NEAREST step (only for points still empty): GenerateNearTable to polygons; keep ties at min distance.
empty_lyr = arcpy.management.MakeFeatureLayer(work_pts, "pts_empty",
    f"{PERMITS_FIELD} IS NULL OR {PERMITS_FIELD} = ''")
if int(arcpy.management.GetCount(empty_lyr)[0]) > 0:
    near_tbl = arcpy.CreateUniqueName("near_polys", scratch)
    arcpy.analysis.GenerateNearTable(
        in_features=empty_lyr,
        near_features=polys_fc,
        out_table=near_tbl,
        search_radius=NEAR_SEARCH_RADIUS,  # big enough; ensures a nearest is returned
        location="NO_LOCATION",
        angle="NO_ANGLE",
        closest="ALL",                     # return all candidates within radius
        method="PLANAR"
    )
    arcpy.management.Delete(empty_lyr)

    # bring PermitNo directly onto the near table (no field-name ambiguity)
    poly_oid = arcpy.Describe(polys_fc).OIDFieldName
    arcpy.management.JoinField(near_tbl, "NEAR_FID", polys_fc, poly_oid, [PERMIT_FIELD])

    # per point: compute min NEAR_DIST; collect all PermitNo at that min (ties)
    min_d = {}         # IN_FID -> min distance
    perm_sets = {}     # IN_FID -> set of PermitNo at min distance
    with arcpy.da.SearchCursor(near_tbl, ["IN_FID", "NEAR_DIST", PERMIT_FIELD]) as cur:
        for in_oid, dist, p in cur:
            if dist is None:
                continue
            if (in_oid not in min_d) or (dist < min_d[in_oid] - EPS):
                min_d[in_oid] = dist
                perm_sets[in_oid] = set()
            if abs(dist - min_d[in_oid]) <= EPS and p not in (None, ""):
                perm_sets[in_oid].add(str(p).strip())

    # write nearest results
    with arcpy.da.UpdateCursor(work_pts, [pt_oid, PERMITS_FIELD, NEARDIST_FIELD, MATCHMODE_FIELD]) as u:
        for oid, perms, d, mode in u:
            if (not perms) and (oid in min_d):
                u.updateRow([oid, ",".join(sorted(perm_sets.get(oid, set()))),
                             float(min_d[oid]), "nearest"])

# 3) push to final output
if arcpy.Exists(out_fc):
    try: arcpy.management.Delete(out_fc)
    except: pass
arcpy.management.CopyFeatures(work_pts, out_fc)
print(f"✔ Done → {out_fc}")
print(f"   Inside matches: {updated_inside}")
