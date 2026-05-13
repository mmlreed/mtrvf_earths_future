# -*- coding: utf-8 -*-
"""
Created on Mon Aug 18 12:20:16 2025

@author: miles
"""
#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import pandas as pd

FTYPE = {"G":"gully","L":"landslide"}
FLOC  = {"F":"fill_interior","P":"fill_perimeter"}

def norm(v):
    s = str(v).strip()
    try: return str(int(s))
    except: return s

def load_json_loose(p: Path):
    t = p.read_text(encoding="utf-8").strip()
    if not t.startswith("{"): t = "{\n" + t.rstrip(",\n") + "\n}"
    return json.loads(t)

def main():
    ap = argparse.ArgumentParser(description="Diagnose EID↔fid gaps; optionally fill and augment.")
    ap.add_argument("json_in", type=Path)
    ap.add_argument("csv_in", type=Path)
    ap.add_argument("json_out", type=Path)
    ap.add_argument("--eid-col", default="EID")
    ap.add_argument("--type-col", default="Gully_Land")
    ap.add_argument("--loc-col",  default="Fill_Peri")
    ap.add_argument("--dod-col",  default="DoD")
    ap.add_argument("--add-missing", action="store_true",
                    help="Create stub JSON records for EIDs missing in JSON (permits empty).")
    args = ap.parse_args()

    db = load_json_loose(args.json_in)
    df = pd.read_csv(args.csv_in, dtype=str, keep_default_na=False)

    # JSON ids from per-record fid
    by_fid = {}
    missing_fid_count = 0
    for rec in db.values():
        if isinstance(rec, dict) and "fid" in rec:
            by_fid[norm(rec["fid"])] = rec
        else:
            missing_fid_count += 1

    # CSV ids
    if args.eid_col not in df.columns:
        raise SystemExit(f"CSV missing '{args.eid_col}'. Columns: {list(df.columns)}")
    csv_ids = df[args.eid_col].map(norm)
    csv_id_set = set(csv_ids)

    # Diagnostics
    json_id_set = set(by_fid.keys())
    overlap = csv_id_set & json_id_set
    csv_only = sorted(list(csv_id_set - json_id_set))[:20]
    json_only = sorted(list(json_id_set - csv_id_set))[:20]
    dup_csv = sorted(csv_ids[csv_ids.duplicated()].unique().tolist())[:10]

    print(f"JSON records with fid: {len(by_fid)} (records missing fid: {missing_fid_count})")
    print(f"CSV rows: {len(df)}  |  CSV unique EID: {len(csv_id_set)}")
    print(f"Overlap: {len(overlap)}")
    if csv_only:  print("CSV-only (first 20):", csv_only)
    if json_only: print("JSON-only (first 20):", json_only)
    if dup_csv:   print("Duplicate EIDs in CSV (sample):", dup_csv)

    # Optionally add stub records for CSV-only EIDs
    if args.add_missing:
        to_add = csv_id_set - json_id_set
        for eid in to_add:
            # Minimal stub; adjust if you want different defaults
            db[eid] = {"fid": int(eid) if eid.isdigit() else eid, "permits": {}, "attributes": {}}
            by_fid[eid] = db[eid]
        print(f"Added stubs for {len(to_add)} missing EIDs.")

    # Augment attributes for all matched fids
    ftype_map, floc_map = FTYPE, FLOC
    def dod_bool(x):
        x = (x or "").strip().upper()
        return True if x=="Y" else False if x=="N" else None

    csv_map = {norm(r[args.eid_col]): r for _, r in df.iterrows()}
    matched = 0
    for fid, rec in by_fid.items():
        row = csv_map.get(fid)
        if row is None:
            continue
        g = (row.get(args.type_col,"") or "").strip().upper()
        l = (row.get(args.loc_col,"")  or "").strip().upper()
        d = (row.get(args.dod_col,"")  or "").strip().upper()
        attrs = rec.setdefault("attributes", {})
        attrs.update({
            "feature_type": ftype_map.get(g, g or None),
            "feature_type_code": g or None,
            "landscape_location": floc_map.get(l, l or None),
            "landscape_location_code": l or None,
            "DoD_code": d or None,
            "active_between_lidar": dod_bool(d),
        })
        matched += 1

    print(f"Matched/updated: {matched} of {len(by_fid)}")
    args.json_out.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote: {args.json_out}")

if __name__ == "__main__":
    main()
