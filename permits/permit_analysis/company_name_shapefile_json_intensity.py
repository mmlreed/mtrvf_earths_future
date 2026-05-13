#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

ACRE_TO_KM2 = 0.0040468564224  # exact conversion

_RE_MULTI_WS = re.compile(r"\s+")
_RE_TRAILING_DOT_ZERO = re.compile(r"^(\d+)\.0+$")

DEFAULT_PERMIT_FIELD_CANDIDATES = [
    "PERMIT_NUMBER", "PERMIT NO", "PERMIT_NO", "PERMITNUM", "PERMITNUMB", "PERMITNBR",
    "PERMIT", "PER_NO", "PER NUMBER", "PER_NUM", "PERMITID", "PERMIT ID",
    "Permit Number", "Permit_Number", "permit_number", "permitno", "permit_no",
]

def clean_permit_number(x) -> str:
    """Normalize permit numbers for matching across JSON/CSV."""
    if x is None:
        return ""
    s = str(x).strip()
    s = _RE_MULTI_WS.sub("", s)  # remove ALL whitespace
    s = s.upper()

    m = _RE_TRAILING_DOT_ZERO.match(s)
    if m:
        return m.group(1)

    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]

    return s

def parse_float_maybe(x):
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None

def find_region_csv(region: str, csv_dir: str, pattern: str | None) -> str | None:
    """
    Find the CSV for a region.
      1) if pattern provided: csv_dir / pattern.format(region=region)
      2) else try {region}.csv
      3) else first CSV containing region token (case-insensitive)
    """
    if not region:
        return None
    region_token = str(region).strip()
    if not region_token:
        return None

    if pattern:
        candidate = os.path.join(csv_dir, pattern.format(region=region_token))
        if os.path.isfile(candidate):
            return candidate

    exact = os.path.join(csv_dir, f"{region_token}.csv")
    if os.path.isfile(exact):
        return exact

    region_lower = region_token.lower()
    hits = []
    for fn in os.listdir(csv_dir):
        if fn.lower().endswith(".csv") and region_lower in fn.lower():
            hits.append(os.path.join(csv_dir, fn))

    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        hits.sort(key=lambda p: (len(os.path.basename(p)), os.path.basename(p).lower()))
        return hits[0]
    return None

def load_region_lookup(csv_path: str, per_name_field: str, acres_field: str,
                       permit_field: str | None) -> tuple[dict, str, str, str]:
    """
    Returns:
      permit_map: {permit_clean: {"PER_NAME": str, "Calc_Acres": float_or_None}}
      permit_field_used, per_name_field_used, acres_field_used
    """
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        header = [h.strip() for h in reader.fieldnames if h is not None]
        header_upper = {h.upper(): h for h in header}

        # permit field detection
        permit_field_used = permit_field
        if permit_field_used is None:
            for cand in DEFAULT_PERMIT_FIELD_CANDIDATES:
                if cand.upper() in header_upper:
                    permit_field_used = header_upper[cand.upper()]
                    break
            if permit_field_used is None:
                for h in header:
                    hu = h.upper()
                    if "PERMIT" in hu or hu in {"PER", "PERNO", "PER_NO"}:
                        permit_field_used = h
                        break
        if permit_field_used is None:
            raise ValueError(f"Could not detect permit field in {csv_path}. Use --csv-permit-field.")

        # case-insensitive field resolution for PER_NAME / Calc_Acres
        def resolve_field(field_name: str) -> str:
            if field_name in header:
                return field_name
            if field_name.upper() in header_upper:
                return header_upper[field_name.upper()]
            raise ValueError(f"Field '{field_name}' not found in {csv_path}. Available: {header}")

        per_name_field_used = resolve_field(per_name_field)
        acres_field_used = resolve_field(acres_field)

        permit_map = {}
        for row in reader:
            p_raw = row.get(permit_field_used, "")
            p = clean_permit_number(p_raw)
            if not p:
                continue

            per_name = (row.get(per_name_field_used, "") or "").strip()
            acres = parse_float_maybe(row.get(acres_field_used, ""))

            # keep first non-empty PER_NAME; keep first non-null acres
            if p not in permit_map:
                permit_map[p] = {"PER_NAME": per_name, "Calc_Acres": acres}
            else:
                if not permit_map[p].get("PER_NAME") and per_name:
                    permit_map[p]["PER_NAME"] = per_name
                if permit_map[p].get("Calc_Acres") is None and acres is not None:
                    permit_map[p]["Calc_Acres"] = acres

        return permit_map, permit_field_used, per_name_field_used, acres_field_used

def main():
    ap = argparse.ArgumentParser(
        description="Aggregate unique features per permit from JSON, join PER_NAME and Calc_Acres from region CSVs, "
                    "aggregate area by PER_NAME, and compute area-per-feature."
    )
    ap.add_argument("--json-db", required=True, help="Path to combined JSON database")
    ap.add_argument("--region-csv-dir", required=True, help="Directory containing regional CSVs")
    ap.add_argument("--out-csv", required=True, help="Output CSV path")

    ap.add_argument("--per-name-field", default="PER_NAME", help="Company field in regional CSV (default: PER_NAME)")
    ap.add_argument("--acres-field", default="Calc_Acres", help="Acres field in regional CSV (default: Calc_Acres)")
    ap.add_argument("--csv-permit-field", default=None, help="Permit number field in CSV (default: auto-detect)")
    ap.add_argument("--region-csv-pattern", default=None,
                    help="Optional: pattern like 'permits_{region}.csv' or '{region}_permits.csv'")

    ap.add_argument("--use-dod-only", action="store_true",
                    help="If set, only count features with DoD == 'Y' (from top-level feature entry)")
    ap.add_argument("--write-permit-table", default=None,
                    help="Optional: write a per-permit table CSV for QA/debug (path)")

    args = ap.parse_args()

    # Load JSON
    with open(args.json_db, "r", encoding="utf-8") as f:
        db = json.load(f)

    # 1) Build permit -> set(features) (unique) so counts are unique per permit
    # key: (region, permit_no)
    permit_to_features = defaultdict(set)

    n_features_total = 0
    n_features_used = 0

    for feature_id, feature in db.items():
        n_features_total += 1

        if args.use_dod_only:
            dod = (feature.get("DoD") or "").strip().upper()
            if dod != "Y":
                continue

        n_features_used += 1

        region = (feature.get("region") or feature.get("Region") or "").strip()
        permits = feature.get("permits") or {}
        if not isinstance(permits, dict):
            continue

        for permit_key, permit_obj in permits.items():
            if isinstance(permit_obj, dict):
                permit_no = clean_permit_number(permit_obj.get("Permit Number", permit_key))
            else:
                permit_no = clean_permit_number(permit_key)

            if not permit_no:
                continue

            permit_to_features[(region, permit_no)].add(feature_id)

    # 2) Load region CSVs as needed and build per-permit attributes
    region_cache = {}  # region -> permit_map
    missing_region_csv = set()
    unmatched_permits = 0
    missing_acres = 0
    missing_per_name = 0

    permit_rows = []  # per-permit table

    for (region, permit_no), feat_set in permit_to_features.items():
        # load region map
        permit_map = None
        if region in region_cache:
            permit_map = region_cache[region]
        else:
            csv_path = find_region_csv(region, args.region_csv_dir, args.region_csv_pattern)
            if csv_path is None:
                missing_region_csv.add(region)
                region_cache[region] = None
                permit_map = None
            else:
                permit_map, pf_used, pn_used, ac_used = load_region_lookup(
                    csv_path=csv_path,
                    per_name_field=args.per_name_field,
                    acres_field=args.acres_field,
                    permit_field=args.csv_permit_field
                )
                region_cache[region] = permit_map

        per_name = ""
        acres = None

        if permit_map is not None:
            rec = permit_map.get(permit_no)
            if rec is None:
                unmatched_permits += 1
            else:
                per_name = (rec.get("PER_NAME") or "").strip()
                acres = rec.get("Calc_Acres")
        else:
            # no CSV for that region
            unmatched_permits += 1

        if not per_name:
            missing_per_name += 1
        if acres is None:
            missing_acres += 1

        area_km2 = (acres * ACRE_TO_KM2) if acres is not None else None

        permit_rows.append({
            "region": region,
            "permit_no": permit_no,
            "PER_NAME": per_name,
            "Calc_Acres": acres if acres is not None else "",
            "area_km2": area_km2 if area_km2 is not None else "",
            "n_unique_features_on_permit": len(feat_set),
        })

    # Optional: write per-permit QA table
    if args.write_permit_table:
        outp = os.path.abspath(args.write_permit_table)
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        with open(outp, "w", newline="", encoding="utf-8") as f:
            fnames = ["region","permit_no","PER_NAME","Calc_Acres","area_km2","n_unique_features_on_permit"]
            w = csv.DictWriter(f, fieldnames=fnames)
            w.writeheader()
            for r in sorted(permit_rows, key=lambda x: (x["region"], x["permit_no"])):
                w.writerow(r)

    # 3) Aggregate by PER_NAME: sum area once per permit + sum feature counts across permits
    company = defaultdict(lambda: {
        "n_permits": 0,
        "n_features_total": 0,
        "area_km2_total": 0.0,
        "n_permits_missing_area": 0,
        "n_permits_missing_name": 0,
    })

    for r in permit_rows:
        name = (r["PER_NAME"] or "").strip()
        if not name:
            name = "__MISSING_PER_NAME__"

        company[name]["n_permits"] += 1
        company[name]["n_features_total"] += int(r["n_unique_features_on_permit"])

        if r["area_km2"] == "" or r["area_km2"] is None:
            company[name]["n_permits_missing_area"] += 1
        else:
            company[name]["area_km2_total"] += float(r["area_km2"])

        if name == "__MISSING_PER_NAME__":
            company[name]["n_permits_missing_name"] += 1

    # 4) Build output rows
    out_rows = []
    for name, rec in company.items():
        nfeat = rec["n_features_total"]
        area = rec["area_km2_total"]

        km2_per_feature = (area / nfeat) if (nfeat > 0 and area > 0) else ""
        features_per_km2 = (nfeat / area) if (area > 0) else ""

        out_rows.append({
            "PER_NAME": name,
            "n_permits": rec["n_permits"],
            "n_features_total": nfeat,
            "area_km2_total": area,
            "km2_per_feature": km2_per_feature,
            "features_per_km2": features_per_km2,
            "n_permits_missing_area": rec["n_permits_missing_area"],
        })

    # sort: most “dense” first if possible (features per km2), else by features
    def sort_key(r):
        fpk = r["features_per_km2"]
        if fpk == "" or fpk is None:
            return (-1e30, r["n_features_total"])
        return (float(fpk), r["n_features_total"])

    out_rows.sort(key=sort_key, reverse=True)

    # Write output
    out_csv = os.path.abspath(args.out_csv)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = [
        "PER_NAME",
        "n_permits",
        "n_features_total",
        "area_km2_total",
        "km2_per_feature",
        "features_per_km2",
        "n_permits_missing_area",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # Summary
    print("Done.")
    print(f"  JSON features total: {n_features_total}")
    if args.use_dod_only:
        print(f"  JSON features used (DoD==Y): {n_features_used}")
    else:
        print(f"  JSON features used: {n_features_used}")
    print(f"  Unique (region,permit) pairs: {len(permit_to_features)}")
    print(f"  Output CSV: {out_csv}")
    if missing_region_csv:
        print(f"  Missing region CSVs ({len(missing_region_csv)}): {sorted(missing_region_csv)}")
    print(f"  Permit lookups not found in region CSV (or region CSV missing): {unmatched_permits}")
    print(f"  Permits missing PER_NAME after lookup: {missing_per_name}")
    print(f"  Permits missing Calc_Acres after lookup: {missing_acres}")
    if args.write_permit_table:
        print(f"  Wrote per-permit QA table: {os.path.abspath(args.write_permit_table)}")

if __name__ == "__main__":
    main()
