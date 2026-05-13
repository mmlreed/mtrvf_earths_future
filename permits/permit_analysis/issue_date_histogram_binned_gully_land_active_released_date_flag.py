#!/usr/bin/env python3
# 5-year Issue-Date histogram from combined multi-region JSON
# De-dupe scope: feature (default), none, region, global
# Date source (configurable): earliest of Issue Date or any Transfer History date, OR Issue Date only
# Stacked histogram by feature-level Gully_Land flag (G vs L). Ignores rare 'm'.

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from collections import Counter
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# ---------- Helpers ----------
def _lazy_import_matplotlib():
    import matplotlib.pyplot as plt
    return plt

DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y", "%m/%d/%y", "%Y/%m/%d")
REGION_KEY_RE  = re.compile(r"^([A-Z]+)_[0-9]+$")   # DEMOCRAT_771 -> DEMOCRAT
FEATURE_KEY_RE = REGION_KEY_RE                      # feature_id pattern

# Mine Status matching (robust to case/whitespace). Note: \bACTIVE avoids matching "INACTIVE".
RE_ACTIVE_OPS = re.compile(r"\bACTIVE\s+OPERATIONS?\b", re.IGNORECASE)

def _parse_any_date(s) -> Optional[datetime]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    # last resort: grab any 4-digit year that looks like 18xx–20xx
    m = re.search(r"(?<!\d)(18|19|20)\d{2}(?!\d)", s)
    return datetime(int(m.group(0)), 1, 1) if m else None

def permit_date(permit_dict: dict, date_source: str = "earliest") -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    date_source:
      - 'earliest': earliest of Issue Date and any Transfer History dates
      - 'issue_only': Issue Date only (ignores Transfer History)
    Returns: (dt_used, dt_issue)
    """
    dt_issue = _parse_any_date(permit_dict.get("Issue Date") or permit_dict.get("issue date"))

    if date_source == "issue_only":
        return dt_issue, dt_issue

    # date_source == 'earliest'
    dates = []
    if dt_issue:
        dates.append(dt_issue)

    th = permit_dict.get("Transfer History") or permit_dict.get("transfer history") or []
    if isinstance(th, list):
        for rec in th:
            if isinstance(rec, dict):
                dt = _parse_any_date(rec.get("Date") or rec.get("date"))
                if dt:
                    dates.append(dt)

    return (min(dates) if dates else None), dt_issue

def _canon(s: str) -> str:
    return ("" if s is None else str(s)).strip().upper()

def _mine_status_raw(pdict: dict) -> str:
    if not isinstance(pdict, dict):
        return ""
    return pdict.get("Mine Status") or pdict.get("mine status") or ""

def _mine_status_norm(pdict: dict) -> str:
    return _canon(_mine_status_raw(pdict))

def _is_active_operations(mine_status_raw_or_norm: str) -> bool:
    s = str(mine_status_raw_or_norm or "").strip()
    if not s:
        return False
    return bool(RE_ACTIVE_OPS.search(s))

def _is_permit_released(mine_status_norm: str) -> bool:
    return _canon(mine_status_norm) == "PERMIT RELEASED"

def _valid_permit_number(pn: str, allow_nondigit: bool, keep_x: bool) -> Optional[str]:
    if pn is None:
        return None
    s = str(pn).strip().upper()
    if s in {"", "UNKNOWN"}:
        return None
    if (not keep_x) and ("X" in s):
        return None  # e.g., 657477X
    if allow_nondigit:
        return s
    return s if re.fullmatch(r"\d+", s) else None

def _looks_like_permit_dict(d: dict) -> bool:
    if not isinstance(d, dict):
        return False
    keys = {str(k).lower() for k in d}
    return any("permit" in k and "number" in k for k in keys) and any("issue" in k and "date" in k for k in keys)

def _normalize_gully_land(raw_val) -> Optional[str]:
    """
    Normalize feature-level Gully_Land to:
      - 'G' for gully
      - 'L' for landslide
    Ignore (return None):
      - 'm' (special)
      - missing/unknown/anything else
    """
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    sU = s.upper()

    # Ignore special indicator
    if sU == "M":
        return None

    # Accept single-letter codes
    if sU == "G":
        return "G"
    if sU == "L":
        return "L"

    # Optional mild robustness (if someone stored words)
    # (kept conservative to avoid accidental matches)
    if sU.startswith("GULL"):
        return "G"
    if sU.startswith("LAND"):
        return "L"

    return None

def walk_permits(node, key=None, carried_region=None, carried_feature_id=None, path=()):
    """
    Yield rows: {feature_id, mine_region, permit_number, permit_dict}
    - feature_id: nearest ancestor key like DEMOCRAT_771; prefer node['regional_fid'] if present
    - mine_region: from node['region'] or the prefix of feature_id
    """
    # Update feature_id & region from keys like DEMOCRAT_771
    if isinstance(key, str) and FEATURE_KEY_RE.match(key):
        carried_feature_id = key
        carried_region = key.split("_", 1)[0]

    if isinstance(node, dict):
        feature_here = node.get("regional_fid") or carried_feature_id
        mine_region_here = (
            node.get("region")
            or (
                feature_here.split("_", 1)[0]
                if isinstance(feature_here, str) and "_" in feature_here
                else carried_region
            )
        )

        # A) explicit 'permits' mapping
        permd = node.get("permits")
        if isinstance(permd, dict):
            for k2, v2 in permd.items():
                if isinstance(v2, dict) and _looks_like_permit_dict(v2):
                    pn = _canon(v2.get("Permit Number") or v2.get("permit number"))
                    yield {
                        "feature_id": feature_here,
                        "mine_region": mine_region_here,
                        "permit_number": pn,
                        "permit_dict": v2,
                    }
                else:
                    yield from walk_permits(
                        v2,
                        key=k2,
                        carried_region=mine_region_here,
                        carried_feature_id=feature_here,
                        path=path + (str(key) if key else "", "permits", str(k2)),
                    )
            for k, v in node.items():
                if k == "permits":
                    continue
                yield from walk_permits(
                    v,
                    key=k,
                    carried_region=mine_region_here,
                    carried_feature_id=feature_here,
                    path=path + (str(k),),
                )
            return

        # B) standalone permit dict (rare)
        if _looks_like_permit_dict(node):
            pn = None
            for k, v in node.items():
                if pn is None and ("permit" in str(k).lower() and "number" in str(k).lower()):
                    pn = _canon(v)
            yield {
                "feature_id": feature_here,
                "mine_region": mine_region_here,
                "permit_number": pn,
                "permit_dict": node,
            }
            return

        # C) generic dict → recurse
        for k, v in node.items():
            yield from walk_permits(
                v,
                key=k,
                carried_region=mine_region_here,
                carried_feature_id=feature_here,
                path=path + (str(k),),
            )

    elif isinstance(node, list):
        for idx, item in enumerate(node):
            yield from walk_permits(
                item,
                key=None,
                carried_region=carried_region,
                carried_feature_id=carried_feature_id,
                path=path + (f"[{idx}]",),
            )

def make_bins(years, bin_size=5, align_to=None):
    y_min, y_max = min(years), max(years)
    base = align_to if isinstance(align_to, int) else y_min
    start = base + bin_size * math.floor((y_min - base) / bin_size)
    end   = base + bin_size * math.ceil((y_max + 1 - base) / bin_size) - 1
    return [(s, s + bin_size - 1, f"{s}–{s + bin_size - 1}") for s in range(start, end + 1, bin_size)]

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(
        description="5-year histogram using Issue and/or Transfer dates; feature-scoped by default. Stacked by Gully_Land (G vs L)."
    )
    ap.add_argument("-i", "--input", required=True, help="Path to all_regions.json")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: alongside input)")
    ap.add_argument("--bin-size", type=int, default=5)
    ap.add_argument("--align-to", type=int, default=1975)
    ap.add_argument("--min-year", type=int, default=1979)
    ap.add_argument("--max-year", type=int, default=datetime.now().year)
    ap.add_argument("--dedupe-scope", choices=["feature", "none", "region", "global"], default="feature",
                    help="feature=1 per (feature_id, permit) [default]; none=all; region=1 per (mine_region, permit); global=1 per permit")
    ap.add_argument("--allow-nondigit-permit", action="store_true")
    ap.add_argument("--keep-x-permits", action="store_true")
    ap.add_argument("--surface-only", action="store_true", help="Keep only Primary Mine Type containing 'SURFACE'")

    ap.add_argument("--date-source", choices=["earliest", "issue_only"], default="earliest",
                    help="earliest = earliest of Issue Date and Transfer History (default); issue_only = ignore transfer history")

    # Mine Status logic (defaults match your intent)
    ap.add_argument("--keep-active-features", action="store_true",
                    help="By default, drop any feature that has any permit with Mine Status='Active Operations'. Set this to keep them.")
    ap.add_argument("--include-nonreleased", action="store_true",
                    help="By default, only include permits with Mine Status='Permit Released'. Set this to include all statuses (after feature-level filtering).")

    ap.add_argument("--emit-date-shifts", action="store_true",
                    help="Write CSV of rows where dt_used != Issue Date (only meaningful when --date-source earliest)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir) if args.out_dir else in_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(in_path.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------------
    # Feature-level Gully_Land map (G vs L); ignore 'm' and missing/other
    # ---------------------------------------------------------------------
    feature_gl_map = {}
    gl_counts = Counter()

    if isinstance(data, dict):
        for fid, node in data.items():
            if not isinstance(node, dict):
                continue
            raw = node.get("Gully_Land")
            if raw is None:
                raw = node.get("gully_land")
            gl = _normalize_gully_land(raw)
            if gl is None:
                # track why (missing vs m vs other)
                if raw is None or str(raw).strip() == "":
                    gl_counts["<MISSING>"] += 1
                else:
                    ru = str(raw).strip().upper()
                    if ru == "M":
                        gl_counts["IGNORED_M"] += 1
                    else:
                        gl_counts["<OTHER>"] += 1
            else:
                feature_gl_map[fid] = gl
                gl_counts[gl] += 1

    print(f"[DEBUG] Gully_Land mapping (feature-level): G={gl_counts.get('G',0):,} | L={gl_counts.get('L',0):,} | ignored_m={gl_counts.get('IGNORED_M',0):,} | missing={gl_counts.get('<MISSING>',0):,} | other={gl_counts.get('<OTHER>',0):,}")

    # ---------------------------------------------------------------------
    # PASS 1: Identify features to drop if ANY associated permit is Active Ops
    # ---------------------------------------------------------------------
    permit_records_scanned = 0
    features_seen = set()
    active_features = set()

    for rec in walk_permits(data):
        permit_records_scanned += 1
        fid = rec.get("feature_id")
        if fid is not None:
            features_seen.add(fid)

        if not args.keep_active_features and fid is not None:
            pdict = rec.get("permit_dict") or {}
            ms_raw = _mine_status_raw(pdict)
            ms_norm = _canon(ms_raw) if ms_raw else ""
            if _is_active_operations(ms_raw) or _is_active_operations(ms_norm):
                active_features.add(fid)

    n_features_seen = len(features_seen)
    n_features_dropped_active = 0 if args.keep_active_features else len(active_features)
    n_features_kept_after_active = n_features_seen if args.keep_active_features else (n_features_seen - n_features_dropped_active)

    print(f"[DEBUG] Traversed permit records (pass 1): {permit_records_scanned:,}")
    print(f"[DEBUG] Features seen: {n_features_seen:,}")
    if args.keep_active_features:
        print("[DEBUG] Feature-level Active Operations filter: DISABLED (keeping all features)")
    else:
        print(f"[DEBUG] Feature-level Active Operations filter: dropped {n_features_dropped_active:,} features; kept {n_features_kept_after_active:,}")

    # ---------------------------------------------------------------------
    # PASS 2: Build rows (skip dropped features; apply permit-level filters; require G/L)
    # ---------------------------------------------------------------------
    rows, shifts = [], []

    # Debug counters for pass 2
    pass2_seen = 0
    pass2_skipped_active_feature = 0
    dropped_bad_permit_number = 0
    dropped_surface = 0
    dropped_nonreleased = 0
    kept_released = 0
    dropped_no_date = 0
    dropped_missing_issue_date = 0
    dropped_out_of_range = 0
    dropped_bad_gl = 0

    for rec in walk_permits(data):
        pass2_seen += 1

        fid = rec.get("feature_id")
        if fid is None:
            continue

        # Require feature-level Gully_Land category (G or L); ignore m/missing/other
        gl = feature_gl_map.get(fid)
        if gl not in ("G", "L"):
            dropped_bad_gl += 1
            continue

        if (not args.keep_active_features) and (fid in active_features):
            pass2_skipped_active_feature += 1
            continue

        pn_clean = _valid_permit_number(rec.get("permit_number"), args.allow_nondigit_permit, args.keep_x_permits)
        if not pn_clean:
            dropped_bad_permit_number += 1
            continue

        pdict = rec.get("permit_dict") or {}

        if args.surface_only:
            pmtype = (pdict.get("Primary Mine Type") or pdict.get("primary mine type") or "")
            if "SURFACE" not in str(pmtype).upper():
                dropped_surface += 1
                continue

        ms_norm = _mine_status_norm(pdict)

        if not args.include_nonreleased:
            if not _is_permit_released(ms_norm):
                dropped_nonreleased += 1
                continue
            kept_released += 1

        dt_used, dt_issue = permit_date(pdict, date_source=args.date_source)
        if dt_used is None:
            dropped_no_date += 1
            if args.date_source == "issue_only":
                dropped_missing_issue_date += 1
            continue

        y = dt_used.year
        if not (args.min_year <= y <= args.max_year):
            dropped_out_of_range += 1
            continue

        if args.date_source == "issue_only":
            date_origin = "issue"
        else:
            date_origin = "issue" if (dt_issue is not None and dt_used == dt_issue) else "transfer_or_other"

        rows.append({
            "feature_id": fid,
            "mine_region": rec.get("mine_region"),
            "permit_number": pn_clean,
            "issue_year": y,
            "issue_date_used": dt_used.strftime("%Y-%m-%d"),
            "date_origin": date_origin,
            "Gully_Land": gl,
            "mine_status": _mine_status_raw(pdict),
        })

        if args.emit_date_shifts and args.date_source == "earliest" and dt_issue is not None and dt_issue != dt_used:
            shifts.append({
                "feature_id": fid,
                "mine_region": rec.get("mine_region"),
                "permit_number": pn_clean,
                "issue_date": dt_issue.strftime("%Y-%m-%d"),
                "dt_used": dt_used.strftime("%Y-%m-%d"),
                "delta_years": (dt_issue.year - dt_used.year),
                "Gully_Land": gl,
                "mine_status": _mine_status_raw(pdict),
            })

    # Debug summary for pass 2
    print(f"[DEBUG] Traversed permit records (pass 2): {pass2_seen:,}")
    print(f"[DEBUG] Dropped due to missing/ignored/other Gully_Land (per-permit records): {dropped_bad_gl:,}")
    if not args.keep_active_features:
        print(f"[DEBUG] Permit records skipped because feature was dropped (Active Ops present): {pass2_skipped_active_feature:,}")

    if args.include_nonreleased:
        print("[DEBUG] Permit-level filter Mine Status='Permit Released': DISABLED (including all statuses after feature-level filtering)")
    else:
        print(f"[DEBUG] Permit-level filter Mine Status='Permit Released': kept {kept_released:,}; dropped {dropped_nonreleased:,} non-released")

    if args.date_source == "issue_only":
        print(f"[DEBUG] Date source=issue_only: dropped {dropped_missing_issue_date:,} permits missing Issue Date")

    print(f"[DEBUG] Dropped (bad permit #): {dropped_bad_permit_number:,} | dropped (surface filter): {dropped_surface:,} | dropped (no date): {dropped_no_date:,} | dropped (out of year range): {dropped_out_of_range:,}")

    if not rows:
        print("No permits with parsable dates after filtering.")
        return

    df_all = pd.DataFrame(rows)

    # ---- choose universe (de-dupe scope) ----
    scope = args.dedupe_scope
    scope_label = {
        "feature": "unique per (feature_id, permit)",
        "none":    "all associations (no de-dupe)",
        "region":  "unique per (mine_region, permit)",
        "global":  "unique per permit (global)"
    }[scope]

    if scope == "none":
        base = df_all.copy()
    elif scope == "feature":
        base = (df_all.sort_values(["feature_id", "permit_number", "issue_year"])
                      .drop_duplicates(["feature_id", "permit_number"], keep="first"))
    elif scope == "region":
        base = (df_all.sort_values(["mine_region", "permit_number", "issue_year"])
                      .drop_duplicates(["mine_region", "permit_number"], keep="first"))
    else:  # global
        base = (df_all.sort_values(["permit_number", "issue_year"])
                      .drop_duplicates(["permit_number"], keep="first"))

    # Normalize Gully_Land (defensive)
    base["Gully_Land"] = (
        base["Gully_Land"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    base = base[base["Gully_Land"].isin(["G", "L"])].copy()

    # ---- outputs ----
    cov = base["mine_region"].fillna("NA").value_counts().sort_index()
    cov_path = out_dir / (in_path.stem + f"_region_coverage_{scope}.csv")
    pd.DataFrame({"mine_region": cov.index, "count": cov.values}).to_csv(cov_path, index=False)

    per_csv = out_dir / (in_path.stem + f"_per_permit_issue_year_{scope}.csv")
    base.to_csv(per_csv, index=False)

    if args.emit_date_shifts:
        shift_path = out_dir / (in_path.stem + "_date_shift_report.csv")
        pd.DataFrame(shifts).to_csv(shift_path, index=False)
        print(f"Wrote date shift report: {shift_path}")

    # ---- stacked histogram by Gully_Land ----
    years = base["issue_year"].tolist()
    bins = make_bins(years, bin_size=args.bin_size, align_to=args.align_to)

    # Assign each row to a bin label
    bin_labels = []
    for y in base["issue_year"]:
        assigned = None
        for s, e, lbl in bins:
            if s <= y <= e:
                assigned = lbl
                break
        bin_labels.append(assigned)
    base["bin_label"] = bin_labels

    grouped = (
        base.groupby(["bin_label", "Gully_Land"])
            .size()
            .reset_index(name="count")
    )

    hist_rows = []
    bin_order = [(s, e, lbl) for s, e, lbl in bins]
    for s, e, lbl in bin_order:
        for gl in ("G", "L"):
            sub = grouped[(grouped["bin_label"] == lbl) & (grouped["Gully_Land"] == gl)]
            c = int(sub["count"].iloc[0]) if not sub.empty else 0
            hist_rows.append({
                "bin_start": s,
                "bin_end": e,
                "label": lbl,
                "Gully_Land": gl,
                "count": c,
            })

    hist = pd.DataFrame(hist_rows)

    hist_path = out_dir / (in_path.stem + f"_issue_{args.bin_size}yr_{scope}_GLstacked.csv")
    hist.to_csv(hist_path, index=False)

    if not args.no_plot:
        plt = _lazy_import_matplotlib()

        pivot = hist.pivot(index="label", columns="Gully_Land", values="count").fillna(0)
        pivot = pivot.reindex([lbl for _, _, lbl in bin_order])

        g_vals = pivot["G"] if "G" in pivot.columns else pd.Series(0, index=pivot.index)
        l_vals = pivot["L"] if "L" in pivot.columns else pd.Series(0, index=pivot.index)

        xs = np.arange(len(pivot))
        plt.figure(figsize=(10, 5))

        plt.bar(xs, g_vals.values, label="Gully (G)")
        plt.bar(xs, l_vals.values, bottom=g_vals.values, label="Landslide (L)")

        plt.xticks(xs, pivot.index.tolist(), rotation=45, ha="right")
        plt.xlabel(f"Issue Year (grouped by {args.bin_size}-year bins)")
        plt.ylabel(scope_label)
        plt.title("Permit Issue Dates (binned) — stacked by Gully_Land (G vs L)")
        plt.legend(title="Feature type")

        plt.tight_layout()
        out_png = out_dir / (in_path.stem + f"_issue_{args.bin_size}yr_{scope}_GLstacked.png")
        plt.savefig(out_png, dpi=300)
        plt.close()

    print(f"Rows (after filters): {len(base):,} | scope: {scope} — {scope_label}")
    print(f"Wrote per-permit CSV: {per_csv}")
    print(f"Wrote histogram CSV:  {hist_path}")
    print(f"Wrote region coverage: {cov_path}")

if __name__ == "__main__":
    main()
