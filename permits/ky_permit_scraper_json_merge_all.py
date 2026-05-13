#!/usr/bin/env python3
"""
Merge regional mine-permit JSONs into a master database.

Changes vs. previous version:
- Master JSON is keyed by a unique "regional_fid" = "<REGION>_<fid_local>".
- Preserve original per-file FID as   fid_local (int).
- Add 'region' (derived from filename).
- Merge permits across duplicates with the same (region, fid_local).
- Works with absolute glob patterns on Windows (e.g., Z:\...\*.json).
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, Iterable
from glob import glob as glob_glob

def guess_region(file_path: Path, regex: str | None, group: str = "region", normalize: str | None = None) -> str:
    name = file_path.name
    region = file_path.stem
    if regex:
        m = re.search(regex, name)
        if m and group in m.groupdict() and m.group(group):
            region = m.group(group)
    if normalize == "upper":
        region = region.upper()
    elif normalize == "lower":
        region = region.lower()
    elif normalize == "title":
        region = region.title()
    return region

def iter_input_files(inputs: Iterable[str]) -> Iterable[Path]:
    for pattern in inputs:
        p = Path(pattern)
        if p.is_dir():
            for fp in sorted(p.glob("*.json")):
                if fp.is_file():
                    yield fp
            continue
        matches = glob_glob(pattern, recursive=True)  # supports absolute globs on Windows
        if matches:
            for m in sorted(matches):
                fp = Path(m)
                if fp.is_file():
                    yield fp
            continue
        if p.exists() and p.is_file():
            yield p

def _merge_scalars(a: Any, b: Any) -> Any:
    empty = (None, "", [])
    return b if (a in empty and b not in empty) else a

def _merge_values(a: Any, b: Any) -> Any:
    if a is None: return b
    if b is None: return a
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, vb in b.items():
            va = out.get(k)
            out[k] = _merge_values(va, vb) if va is not None else vb
        return out
    if isinstance(a, list) and isinstance(b, list):
        seen, out = set(), []
        def add(x):
            key = json.dumps(x, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key); out.append(x)
        for x in a: add(x)
        for x in b: add(x)
        return out
    return _merge_scalars(a, b)

def merge_feature_records(existing: Dict[str, Any] | None,
                          incoming: Dict[str, Any],
                          region: str,
                          regional_fid: str,
                          fid_local: int | str) -> "OrderedDict[str, Any]":
    out = OrderedDict()
    out["regional_fid"] = existing.get("regional_fid", regional_fid) if existing else regional_fid
    # fid_local as int when possible
    try:
        fid_local_int = int(fid_local)
    except Exception:
        fid_local_int = fid_local
    out["fid_local"] = existing.get("fid_local", fid_local_int) if existing else fid_local_int
    out["region"] = existing.get("region", region) if existing else region

    # Merge 'permits'
    permits_merged: Dict[str, Any] = {}
    for src in (existing or {}, incoming):
        perms = src.get("permits", {})
        for pnum, pdata in perms.items():
            if pnum in permits_merged:
                permits_merged[pnum] = _merge_values(permits_merged[pnum], pdata)
            else:
                permits_merged[pnum] = pdata
    out["permits"] = permits_merged

    # Any other top-level keys (excluding the ones we manage)
    keep_after = set((existing or {}).keys()) | set(incoming.keys())
    for k in keep_after - {"regional_fid", "fid_local", "region", "fid", "permits"}:
        va = (existing or {}).get(k)
        vb = incoming.get(k)
        out[k] = _merge_values(va, vb)

    return out

def build_regional_fid(region: str, fid_str: str, sep: str = "_", zero_pad: int | None = None) -> str:
    fid_part = fid_str
    if zero_pad:
        try:
            fid_part = f"{int(fid_str):0{zero_pad}d}"
        except Exception:
            pass
    return f"{region}{sep}{fid_part}"

def load_json(fp: Path) -> Dict[str, Any]:
    with fp.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data: Dict[str, Any], out_fp: Path) -> None:
    with out_fp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def main():
    ap = argparse.ArgumentParser(description="Merge regional JSON databases into a master file with unique 'regional_fid'.")
    ap.add_argument("-i", "--inputs", nargs="+", required=True,
                    help="JSON files, directories, or glob patterns (absolute or relative).")
    ap.add_argument("-o", "--output", required=True, help="Path to write master JSON.")
    ap.add_argument("--region-regex", default=None,
                    help="Optional regex with named group (?P<region>...) to extract region from filename.")
    ap.add_argument("--normalize-region", choices=["upper", "lower", "title"], default="upper",
                    help="Normalize the derived region label.")
    ap.add_argument("--sep", default="_", help="Separator between region and fid for regional_fid (default '_').")
    ap.add_argument("--zero-pad", type=int, default=None,
                    help="Zero-pad numeric fid_local when building regional_fid (e.g., 5 -> 00005).")
    args = ap.parse_args()

    master: Dict[str, Any] = OrderedDict()
    files = list(iter_input_files(args.inputs))
    if not files:
        raise SystemExit("No input files found.")

    for fp in files:
        region = guess_region(fp, args.region_regex, normalize=args.normalize_region)
        data = load_json(fp)
        if not isinstance(data, dict):
            raise RuntimeError(f"{fp} does not contain a top-level object/dict.")

        for fid_str, rec in data.items():
            if not isinstance(rec, dict):
                continue

            # Prefer the internal 'fid' if present; fall back to the key text
            fid_local = rec.get("fid", fid_str)
            fid_local_str = str(fid_local)

            # Build unique key for this (region, fid_local)
            regional_fid = build_regional_fid(region, fid_local_str, sep=args.sep, zero_pad=args.zero_pad)

            existing = master.get(regional_fid)
            merged = merge_feature_records(existing, rec, region, regional_fid, fid_local)

            # Ensure we never leak the old ambiguous 'fid' name at top-level
            if "fid" in merged:
                # rename to fid_local already handled; keep top-level clean
                merged.pop("fid", None)

            master[regional_fid] = merged

    save_json(master, Path(args.output))

if __name__ == "__main__":
    main()
