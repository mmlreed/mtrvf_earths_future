from pathlib import Path
import argparse, json, re, sys
import pandas as pd

# ========= Helpers for region & column normalization =========

_ZW = re.compile(r'[\u200B-\u200D\uFEFF]')
_CTRL = re.compile(r'[\x00-\x1f\x7f]')

def clean_text(s: str) -> str:
    s = _ZW.sub("", str(s))
    s = _CTRL.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def region_key(s: str) -> str:
    # Lower, strip, then drop non-alphanumerics so 'Tip-Top ' → 'tiptop'
    s = clean_text(s).casefold()
    return re.sub(r'[^a-z0-9]+', '', s)

def col_key(s: str) -> str:
    # Lower, strip, then drop non-alphanumerics so 'DoD 2-1' → 'dod21'
    s = clean_text(s).casefold()
    return re.sub(r'[^a-z0-9]+', '', s)

# ========= Region inference (same behavior) =========

def infer_region_name(fp: Path, regex: str | None, split: str | None) -> str:
    stem = fp.stem  # e.g., "rowdy_twi"
    if regex:
        m = re.search(regex, stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    if split:
        return stem.split(split)[0]
    # default: prefix before first underscore, else whole stem
    return stem.split("_")[0] if "_" in stem else stem

# ========= Loading helpers (same behavior, with JSON map support) =========

def load_expected(path):
    if not path:
        return None
    txt = Path(path).read_text(encoding="utf-8").strip()
    if txt.startswith("["):
        return json.loads(txt)  # JSON list
    return [ln.strip() for ln in txt.splitlines() if ln.strip()]  # one col per line

def load_rename_map(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("--rename-map must be a JSON object with 'global' and/or 'by_region'")
    # Normalize structure
    data.setdefault("global", {})
    data.setdefault("by_region", {})
    return data

def expand_inputs(items, pattern):
    files = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(p.glob(pattern)))
        else:
            # allow shell globs passed as a single arg
            if any(ch in item for ch in "*?[]"):
                files.extend(sorted(Path().glob(item)))
            else:
                files.append(p)
    return files

# ========= HARD-CODE AREA (edit this for quick wins) =========
# You can keep this empty and use --rename-map JSON, or hardcode here and/or override via JSON.

# The format below specifies, for each CANONICAL destination column in your master CSV,
# which SOURCE columns (by name variants) to coalesce from. Order = priority.
#
# 1) Global defaults (apply to all regions unless the region-specific block overrides):
HARDCODED_RENAME = {
    "global": {
        # Example: map any of these to your master DoD_2_1 column (first non-null wins)
        # "DoD_2_1": ["DoD_2_1", "DoD 2-1", "DoD_1_2"],
        # Example: map single 'DoD' to your DoD_3_2 column by default
        # "DoD_3_2": ["DoD_3_2", "DoD 3-2", "DoD"],
    },
    # 2) Region-specific overrides (keys are normalized region keys, e.g., 'tiptop', 'jamboree')
    "by_region": {
        "tiptop":   { "DoD_2_1": ["DoD_1_2"], "DoD_3_2": ["DoD_2_3"] },
        "jamboree": { "DoD_3_2": ["DoD"] },
        "rowdy":    { "DoD_2_1": ["DoD_1_2"], "DoD_3_2": ["DoD_2_3"] },
        "democrat": { "DoD_2_1": ["DoD_2_1"], "DoD_3_2": ["DoD_3_2"] },
        "hippo":    { "DoD_3_2": ["DoD_3_2"] },
        "rural":    { "DoD_2_1": ["DoD"], "DoD_3_2": ["DoD_3_2"] },
        "napier":   { "DoD_2_1": ["DoD"]},
    }
}

# ========= Column harmonization core =========

def build_effective_map(region: str, hardcoded: dict, from_json: dict):
    """Merge global + region-specific mappings (hardcoded first, then JSON overrides)."""
    eff_global = {}
    eff_by_region = {}

    # start from hardcoded
    if hardcoded:
        eff_global.update(hardcoded.get("global", {}) or {})
        eff_by_region.update(hardcoded.get("by_region", {}) or {})

    # then JSON overrides / merges
    if from_json:
        g = from_json.get("global", {}) or {}
        for k, v in g.items():
            eff_global[k] = v
        br = from_json.get("by_region", {}) or {}
        for rk, d in br.items():
            key = region_key(rk)
            eff_by_region[key] = {**eff_by_region.get(key, {}), **(d or {})}

    # produce region-specific map (region overrides global)
    rkey = region_key(region)
    region_map = {**eff_global, **eff_by_region.get(rkey, {})}
    return region_map  # {canonical_col: [src1, src2, ...]}

def resolve_sources_fuzzy(df_cols, src_names):
    """Return a list of actual df column names (by fuzzy match) for given source name candidates, in order."""
    if not src_names:
        return []
    key_to_actual = {}
    for c in df_cols:
        key_to_actual.setdefault(col_key(c), c)
    out = []
    for name in src_names:
        hit = key_to_actual.get(col_key(name))
        if hit and hit not in out:
            out.append(hit)
    return out

def coalesce_to_canonical(df: pd.DataFrame, canonical: str, src_actuals: list[str]):
    """Create/overwrite df[canonical] as first-non-null across src_actuals (in order)."""
    if not src_actuals:
        # Nothing to map; ensure column exists (NaN) so schema aligns
        if canonical not in df.columns:
            df[canonical] = pd.NA
        return
    # Fast path: one source → rename if canonical missing or identical
    if len(src_actuals) == 1:
        src = src_actuals[0]
        if canonical == src:
            # already good
            return
        if canonical in df.columns:
            # coalesce: fill nulls only so we don't drop existing values
            df[canonical] = df[canonical].where(df[canonical].notna(), df[src])
        else:
            df.rename(columns={src: canonical}, inplace=True)
        return

    # Multi-source: coalesce by priority (first non-null wins)
    # Keep original if canonical already exists, else build from sources
    if canonical in df.columns:
        # fill only where canonical is NA
        for src in src_actuals:
            if src in df.columns:
                df[canonical] = df[canonical].where(df[canonical].notna(), df[src])
    else:
        # Build new column
        acc = None
        for src in src_actuals:
            if src in df.columns:
                acc = df[src] if acc is None else acc.where(acc.notna(), df[src])
        df[canonical] = acc if acc is not None else pd.NA

# ========= Main combine with header harmonization =========

def combine_metric_csvs(input_files, out_csv, expected_cols=None,
                        region_col="region", region_regex=None, region_split=None,
                        rename_map_json=None, hardcoded_only=False, debug=False):
    input_files = [Path(p) for p in input_files]
    if not input_files:
        raise ValueError("No input files provided.")

    combined = []
    canonical_cols = None
    output_cols = None
    max_fid = -1

    for i, fp in enumerate(input_files):
        df = pd.read_csv(fp)

        # Determine region (string and key)
        region_value = infer_region_name(fp, region_regex, region_split)
        region_norm = region_key(region_value)

        # Build the effective mapping for THIS region
        effective = build_effective_map(region_value, HARDCODED_RENAME, rename_map_json)

        # Apply mapping: for each canonical col in mapping, coalesce from sources
        for canonical, src_names in (effective or {}).items():
            actual_sources = resolve_sources_fuzzy(df.columns, src_names)
            if debug:
                print(f"[DEBUG] {fp.name}: region='{region_value}' → canonical '{canonical}' from {src_names} → matched {actual_sources}", file=sys.stderr)
            if hardcoded_only and not actual_sources:
                # enforce existence (will create empty canonical later via expected_cols)
                if debug:
                    print(f"[DEBUG]   hardcoded_only=True and no sources found for '{canonical}' in '{fp.name}'", file=sys.stderr)
            coalesce_to_canonical(df, canonical, actual_sources)

        # If you provided an expected schema, ensure all expected columns exist (after mapping)
        if i == 0:
            if expected_cols is not None:
                for col in expected_cols:
                    if col not in df.columns:
                        df[col] = pd.NA
                canonical_cols = expected_cols
            else:
                canonical_cols = list(df.columns)
        else:
            for col in canonical_cols:
                if col not in df.columns:
                    df[col] = pd.NA
            df = df[canonical_cols]

        # Add region column at the end unless already present
        df[region_col] = region_value
        if output_cols is None:
            output_cols = canonical_cols if region_col in canonical_cols else canonical_cols + [region_col]

        # FID handling (same logic)
        if "FID" not in df.columns:
            raise ValueError(f"`FID` column missing in {fp}")
        df["FID"] = pd.to_numeric(df["FID"], errors="coerce")

        if df["FID"].isna().any():
            na_idx = df.index[df["FID"].isna()]
            df.loc[na_idx, "FID"] = range(0, len(na_idx))

        current_min = int(df["FID"].min())
        offset = (max_fid + 1) - current_min
        df["FID"] = df["FID"].astype("int64") + offset
        max_fid = int(df["FID"].max())

        combined.append(df[output_cols])

    out = pd.concat(combined, ignore_index=True)
    out["FID"] = out["FID"].astype("int64")
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out):,} rows to {out_csv}")

# ========= CLI =========

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Combine same-metric CSVs into a master CSV; harmonize DoD headers via hardcoded or JSON mapping; re-number FID; add region."
    )
    ap.add_argument("inputs", nargs="+", help="CSV files and/or directories (globs OK)")
    ap.add_argument("-o", "--out", required=True, help="Output master CSV path")
    ap.add_argument("--pattern", default="*.csv", help="Glob used inside directories (default: *.csv)")
    ap.add_argument("--expected-cols", help="Schema file (JSON list or one column per line)")
    ap.add_argument("--region-col", default="region", help="Name of the new region column (default: region)")
    ap.add_argument("--region-regex",
                    help="Regex to extract region from filename stem; use a capturing group, e.g. '^([^_]+)_'")
    ap.add_argument("--region-split",
                    help="Split character to take the prefix from filename stem (e.g., '_' → 'rowdy_twi'→'rowdy')")

    # NEW: header mapping & behavior
    ap.add_argument("--rename-map", help="JSON file describing canonical→[source…] mapping; optional 'by_region' overrides.")
    ap.add_argument("--hardcoded-only", action="store_true",
                    help="Use only the (hardcoded/JSON) mappings for canonical columns; do NOT trust similarly named columns.")
    ap.add_argument("--debug", action="store_true", help="Print mapping decisions")

    args = ap.parse_args()
    files = expand_inputs(args.inputs, args.pattern)
    if not files:
        raise SystemExit("No CSVs found.")
    expected = load_expected(args.expected_cols)
    rename_map_json = load_rename_map(args.rename_map) if args.rename_map else {}

    combine_metric_csvs(
        files,
        args.out,
        expected_cols=expected,
        region_col=args.region_col,
        region_regex=args.region_regex,
        region_split=args.region_split,
        rename_map_json=rename_map_json,
        hardcoded_only=args.hardcoded_only,
        debug=args.debug,
    )
