# -*- coding: utf-8 -*-
"""
seam_length_bucket_aggregator_FINAL.py

Read one or more CSVs of seam/outcrop lengths (e.g., per region) and
map each seam name into the same canonical buckets you used for permit analysis.

NEW (FINAL clumped buckets; post-canonical):
  - Applies a last-pass rewrite of canonical buckets into reporting zones:
      * H10_Tiptop -> H9_Broas_Stockton
      * H7_HighSplint + H8_Francis -> PeachOrchard_Zone
      * H5A_Leatherwood + H6_Prater_Adele -> Hazard_Zone
  - Writes parallel "_final" outputs alongside the canonical outputs.

Outputs (canonical; same as before):
  1) lengths_per_bucket.csv            (sum of lengths across all inputs + row counts)
  2) lengths_region_bucket_matrix.csv  (rows=bucket, cols=region, values=sum length)
  3) counts_region_bucket_matrix.csv   (rows=bucket, cols=region, values=row counts)
  4) unknown_variants.csv              (region, raw_seam, count, total_length)

Additional outputs (final clumped):
  5) lengths_per_bucket_final.csv
  6) lengths_region_bucket_matrix_final.csv
  7) counts_region_bucket_matrix_final.csv
  8) final_variants.csv                (seam_final, raw_seam, count, total_length)

Assumptions:
  - Each input CSV has at least a seam name column and a numeric length column.
  - Default columns are: seam, total_length_km (override via CLI).
  - Region is inferred from the input filename stem, unless overridden with --region-name
    for all files, or remapped via --region-alias "stem=REGION,otherstem=REGION2"

Usage:
  python seam_length_bucket_aggregator_FINAL.py in1.csv in2.csv ... -o OUT_DIR \
      --seam-col seam --length-col total_length_km \
      --alias "pond creek=alma" \
      --alias-csv my_aliases.csv
"""
import argparse, re, sys
from pathlib import Path
from typing import Dict, Tuple, List
import pandas as pd
from collections import defaultdict, Counter

# ----------------- mirror your alias + bucket logic -----------------
DEFAULT_ALIAS_MAP: Dict[str, str] = {
    # common abbreviations/typos
    "haz":"hazard","haz.":"hazard","hz":"hazard","h.":"h",
    "tip top":"tiptop","sky line":"skyline","sky-line":"skyline",
    "fire clay":"fireclay","fireclay rider":"fireclay rider",
    "amburgey":"amburgy",
    # Peach Orchard / Coalburg family
    "po":"peach orchard","p.o.":"peach orchard","peach":"peach orchard",
    "coalburg":"peach orchard","mud seam":"francis",
    # Broas / Hindman / Stockton family
    "hindman":"broas","stockton":"broas",
    # Leatherwood / Prater / Adele family
    "leather wood":"leatherwood","adele ":"adele",
    # Winifrede (WV correlative)
    "win":"winifrede",
    # Clarion (OH/PA correlative; near PR5/H11 horizon)
    "clarion blk":"clarion",
    # UE conveniences + field cruft
    "u e 1":"ue1","u e 2":"ue2","u e 3":"ue3","u.e.1":"ue1","u.e.2":"ue2","u.e.3":"ue3",
    "lower elkhorn":"alma", "hazard no 4":"fireclay", "hazard no 7":"hazard #7", "hazard no 8":"hazard #8",
    "lpo":"peach orchard", "pond creek":"alma", "skylinie #6":"skyline","elkorn #3r":"ue3",
    "elk 3":"ue3","elk 2":"ue2","elk 1":"ue1","low elkhorn":"alma","upcedar grv":"cedar grove",
    "lowedr gr":"cedar grove","hazard 4r":"fireclay","hazard no 9":"hazard 9","winifred c":"winifrede",
    "winnifrede":"winifrede","upper thacker":"amburgy","lower thacker":"ue3",
    # make bare-Hazard policy robust to “Hazard coal”
    "hazard coal":"hazard","hazard seam":"hazard","hazard bed":"hazard","oakley":"hazard #7",
    "hazard no 10":"tiptop", "nosben":"ue3", "fugate":"peach orchard"
}

HAZ = r'(?:hazard|haz|hz|h)'
ELKH = r'(?:elkhorn|elk\s*horn)'
UE   = r'(?:ue|u\.?e\.?)'

CANON_RULES: Tuple[Tuple[re.Pattern, Tuple[str, float, str]], ...] = tuple([
    # H11 / Knob / PR5 (+ Skyline, Richardson, 5 Block). Clarion ≈.
    (re.compile(rf'\b({HAZ})\s*#?\s*11\b|\bknob\b|\bprincess\s*(?:no\.?\s*)?5\b|\bpr\s*5\b|\b5\s*block\b|\bblock\s*5\b|\bskyline\b|\brichardson\b', re.I),
        ('H11_Knob', 0.95, 'direct')),
    (re.compile(r'\bclarion\b', re.I),
        ('H11_Knob', 0.70, 'correlative≈;review')),

    # H10 Tiptop
    (re.compile(rf'\b({HAZ})\s*#?\s*10\b|\btip[ -]?top\b', re.I),
        ('H10_Tiptop', 0.95, 'direct')),

    # H9 Broas / Hindman / Stockton (+ U/L)
    (re.compile(rf'\b({HAZ})\s*#?\s*9\b|\bbroas\b|\bhindman\b|\bstockton\b|\bupper\s*broas\b|\blower\s*broas\b', re.I),
        ('H9_Broas_Stockton', 0.90, 'direct')),

    # H8 Francis / Peach Orchard / Coalburg
    (re.compile(rf'\b({HAZ})\s*#?\s*8\b|\bfrancis\b|\bmud\s*seam\b|\bpeach\s*orchard\b|\bcoalburg\b', re.I),
        ('H8_Francis', 0.85, 'direct/corr')),

    # H7 High Splint (Lower Peach Orchard)
    (re.compile(rf'\b({HAZ})\s*#?\s*7\b|\bhigh\s*splint\b|\blower\s*peach\s*orchard\b', re.I),
        ('H7_HighSplint', 0.90, 'direct')),

    # H6 Prater / Adele; Winifrede ≈
    (re.compile(rf'\b({HAZ})\s*#?\s*6\b|\bprater\b|\badele\b', re.I),
        ('H6_Prater_Adele', 0.90, 'direct')),
    (re.compile(r'\bwinifrede\b', re.I),
        ('H6_Prater_Adele', 0.75, 'WV-correlative≈;review')),

    # H5A Leatherwood (also default for bare “Hazard”)
    (re.compile(rf'\b(?:{HAZ})?\s*#?\s*5\s*-?\s*a\b|\b(?:{HAZ})?\s*#?\s*5a\b|\b(?:{HAZ})\s*#?\s*5\b|\bleatherwood\b', re.I),
        ('H5A_Leatherwood', 0.90, 'direct')),

    # H4 Fire Clay (Jackrock/Dean)
    (re.compile(rf'\b({HAZ})\s*#?\s*4\b|\bfire\s*clay\b|\bjackrock\b|\bdean(?!\w)\b', re.I),
        ('H4_FireClay', 0.95, 'direct')),

    # Hyden beds
    (re.compile(r'\bhaddix\b|\bmeatscaffold\b|\bparsons\b', re.I),
        ('Haddix', 0.95, 'direct')),
    (re.compile(r'\bwhitesburg\b', re.I),
        ('Hyden_Whitesburg', 0.95, 'direct')),
    (re.compile(r'\bfire\s*clay\s*rider\b', re.I),
        ('Hyden_FireClayRider', 0.90, 'direct')),
    (re.compile(r'\bhamlin\b', re.I),
        ('Hyden_Hamlin', 0.95, 'direct')),
    (re.compile(r'\bcopland\b|\btaylor\b', re.I),
        ('Hyden_CoplandTaylor', 0.90, 'direct')),

    # Princess higher numbers (rare)
    (re.compile(rf'\b({HAZ})\s*#?\s*12\b|\bprincess\s*(?:no\.?\s*)?6\b|\bpr\s*6\b', re.I),
        ('H12_Pr6', 0.85, 'direct/rare')),
    (re.compile(rf'\b({HAZ})\s*#?\s*13\b|\bprincess\s*(?:no\.?\s*)?7\b|\bpr\s*7\b', re.I),
        ('H13_Pr7', 0.70, 'direct/rare')),

    # Pikeville – UE & companions
    (re.compile(rf'\bvan\s*lear\b|\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?3\b|\b{UE}\s*-?\s*3\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?3\b|\bcedar\s*grove\b|\bcampbell\s*creek\b', re.I),
        ('Pike_UE3_VanLear', 0.92, 'direct/corr')),
    (re.compile(rf'\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?2\b|\b{UE}\s*-?\s*2\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?2\b|\bgrassy\b', re.I),
        ('Pike_UE2_Grassy', 0.92, 'direct')),
    (re.compile(rf'\balma\b|\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?1\b|\b{UE}\s*-?\s*1\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?1\b', re.I),
        ('Pike_UE1_Alma', 0.92, 'direct')),
    (re.compile(r'\bjellico\b', re.I),
        ('Pike_UE1_Alma', 0.70, 'Upper Cumberland correlative≈;review')),
    (re.compile(r'\bamburg(?:y|ey)\b|\bamburgy\b|\bwilliamson\b', re.I),
        ('Pike_Amburgy_Williamson', 0.90, 'direct/zone')),

    # “Upper Elkhorn” without a number → ambiguous
    (re.compile(r'\bupper\s*elkhorn\b(?!\s*(?:no\.?|#)?\s*\d)\b', re.I),
        ('Pike_UE_ambiguous', 0.50, 'ambiguous; needs number')),

    # Legacy very-low Hazard numbers
    (re.compile(rf'\b({HAZ})\s*#?\s*3\b', re.I), ('Legacy_H3', 0.40, 'likely Whitesburg;review')),
    (re.compile(rf'\b({HAZ})\s*#?\s*2\b', re.I), ('Legacy_H2', 0.40, 'likely Hamlin;review')),
    (re.compile(rf'\b({HAZ})\s*#?\s*1\b', re.I), ('Legacy_H1', 0.40, 'likely Copland/Taylor;review')),
])

def words(s: str):
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", (s or ""))]

def apply_aliases_phrase(tokens: List[str], alias_tok_map: Dict[Tuple[str, ...], List[str]]):
    if not alias_tok_map:
        return tokens
    keys_by_len, max_len = {}, 0
    for k in alias_tok_map:
        L = len(k)
        keys_by_len.setdefault(L, set()).add(k)
        if L > max_len:
            max_len = L
    out = []
    i = 0
    n = len(tokens)
    while i < n:
        matched = False
        for L in range(min(max_len, n - i), 0, -1):
            key = tuple(tokens[i:i+L])
            if key in keys_by_len.get(L, set()):
                out.extend(alias_tok_map[key])
                i += L
                matched = True
                break
        if not matched:
            out.append(tokens[i]); i += 1
    return out

def build_alias_map_tokenized(alias_pairs: Dict[str,str]):
    tok_map = {}
    for src_text, tgt_text in (alias_pairs or {}).items():
        src_tok = words(src_text)
        tgt_tok = words(tgt_text)
        if src_tok and tgt_tok:
            tok_map[tuple(src_tok)] = tgt_tok
    return tok_map

def canonicalize_seam(raw_name: str, alias_tok_map=None) -> Dict[str, str]:
    s = (raw_name or "").strip()
    toks = words(s)
    if alias_tok_map:
        toks = apply_aliases_phrase(toks, alias_tok_map)
    s_norm = " ".join(toks)
    for pat, out in CANON_RULES:
        if pat.search(s_norm):
            return {"canonical": out[0], "raw": s}
    # Policy: bare Hazard → H5A (allow variants like “Hazard coal” via aliases above)
    if re.fullmatch(r'\s*(?:hazard|haz|hz|h)\s*', s_norm, flags=re.I):
        return {"canonical": "H5A_Leatherwood", "raw": s}
    return {"canonical": "UNKNOWN", "raw": s}

# ---------------- Final bucket clumping (post-canonical) ----------------
FINAL_BUCKET_CLUMP_MAP = {
    # Tiptop -> Broas/Hindman/Stockton bucket
    "H10_Tiptop": "H9_Broas_Stockton",

    # High Splint + Francis -> Peach Orchard Zone
    "H7_HighSplint": "PeachOrchard_Zone",
    "H8_Francis": "PeachOrchard_Zone",

    # Leatherwood + Prater/Adele -> Hazard Zone
    "H5A_Leatherwood": "Hazard_Zone",
    "H6_Prater_Adele": "Hazard_Zone",
}

def final_bucket_clump(canonical_bucket: str) -> str:
    if not canonical_bucket:
        return "UNKNOWN"
    return FINAL_BUCKET_CLUMP_MAP.get(canonical_bucket, canonical_bucket)

# ----------------- main aggregation -----------------
def parse_region_aliases(s: str) -> Dict[str,str]:
    out = {}
    if not s:
        return out
    for pair in s.split(","):
        if "=" in pair:
            stem, reg = pair.split("=",1)
            out[stem.strip()] = reg.strip().upper()
    return out

def main():
    p = argparse.ArgumentParser(
        description="Bucket coal seam outcrop length CSVs into canonical seam buckets; also writes FINAL clumped-bucket outputs."
    )
    p.add_argument("input_csvs", nargs="+", help="One or more CSVs (one per region)")
    p.add_argument("-o","--outdir", required=True, help="Output directory")
    p.add_argument("--seam-col", default="seam")
    p.add_argument("--length-col", default="total_length_km")
    p.add_argument("--region-name", default=None, help="Override region name for ALL inputs")
    p.add_argument("--region-alias", default="", help='Map filename stems to region names, e.g., "perry=PERRY,knott=KNOTT"')
    p.add_argument("--alias", action="append", help='Extra alias pairs like "pond creek=alma, broas=broas" (can repeat)')
    p.add_argument("--alias-csv", type=Path, help="CSV with columns alias,target")
    p.add_argument("--no-default-aliases", action="store_true")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Build alias map
    alias_pairs = {} if args.no_default_aliases else dict(DEFAULT_ALIAS_MAP)
    if args.alias:
        for item in args.alias:
            for pair in item.split(","):
                if "=" in pair:
                    a, b = pair.split("=",1)
                    a, b = a.strip().lower(), b.strip().lower()
                    if a and b:
                        alias_pairs[a] = b
    if args.alias_csv:
        df = pd.read_csv(args.alias_csv)
        cols = {c.lower(): c for c in df.columns}
        a = cols.get("alias"); t = cols.get("target")
        if not a or not t:
            raise ValueError("Alias CSV must have columns: alias,target")
        for _, row in df.iterrows():
            src = str(row[a]).strip().lower()
            tgt = str(row[t]).strip().lower()
            if src and tgt:
                alias_pairs[src] = tgt
    alias_tok_map = build_alias_map_tokenized(alias_pairs)

    region_alias = parse_region_aliases(args.region_alias)

    # ---------------- canonical aggregations ----------------
    length_total_c = Counter()                 # canonical bucket -> length sum
    count_total_c  = Counter()                 # canonical bucket -> row count
    length_by_region_c = defaultdict(Counter)  # region -> canonical bucket -> length
    count_by_region_c  = defaultdict(Counter)  # region -> canonical bucket -> count

    # ---------------- final aggregations (post-canonical clumping) ----------------
    length_total_f = Counter()                 # final bucket -> length sum
    count_total_f  = Counter()                 # final bucket -> row count
    length_by_region_f = defaultdict(Counter)  # region -> final bucket -> length
    count_by_region_f  = defaultdict(Counter)  # region -> final bucket -> count

    # Unknown tracking (based on canonical UNKNOWN)
    unknown_variants = defaultdict(lambda: Counter())         # region -> raw -> count
    unknown_length   = defaultdict(lambda: Counter())         # region -> raw -> total length

    # Final variants (useful for auditing what got clumped)
    final_variants_count = defaultdict(Counter)               # final bucket -> raw -> count
    final_variants_len   = defaultdict(lambda: defaultdict(float))  # final bucket -> raw -> total length

    for csv_path in args.input_csvs:
        path = Path(csv_path)
        if not path.exists():
            print(f"WARNING: missing file {path}", file=sys.stderr)
            continue

        df = pd.read_csv(path)
        if args.seam_col not in df.columns or args.length_col not in df.columns:
            raise SystemExit(
                f"CSV {path} missing required columns '{args.seam_col}' and/or '{args.length_col}'"
            )

        region = (args.region_name or region_alias.get(path.stem) or path.stem).upper()

        for _, row in df.iterrows():
            raw = str(row[args.seam_col])
            try:
                L = float(row[args.length_col])
            except Exception:
                continue

            c_bucket = canonicalize_seam(raw, alias_tok_map=alias_tok_map)["canonical"]
            f_bucket = final_bucket_clump(c_bucket)

            # canonical tallies
            length_total_c[c_bucket] += L
            count_total_c[c_bucket]  += 1
            length_by_region_c[region][c_bucket] += L
            count_by_region_c[region][c_bucket]  += 1

            # final tallies
            length_total_f[f_bucket] += L
            count_total_f[f_bucket]  += 1
            length_by_region_f[region][f_bucket] += L
            count_by_region_f[region][f_bucket]  += 1

            # unknown auditing (canonical)
            if c_bucket == "UNKNOWN":
                unknown_variants[region][raw] += 1
                unknown_length[region][raw] += L

            # final variants auditing (what raw names fed each final bucket)
            final_variants_count[f_bucket][raw] += 1
            final_variants_len[f_bucket][raw] += L

    # ---- write canonical outputs (unchanged names) ----
    rows = [{"seam_canonical": b, "total_length": float(L), "row_count": int(count_total_c.get(b, 0))}
            for b, L in length_total_c.items()]
    pd.DataFrame(rows).sort_values("total_length", ascending=False).to_csv(
        outdir / "lengths_per_bucket.csv", index=False
    )

    buckets_c = sorted(length_total_c.keys())
    regions_c = sorted(length_by_region_c.keys())
    mat_len_c = pd.DataFrame(
        {r: {b: float(length_by_region_c[r].get(b, 0.0)) for b in buckets_c} for r in regions_c},
        index=buckets_c
    )
    mat_len_c.to_csv(outdir / "lengths_region_bucket_matrix.csv")

    mat_cnt_c = pd.DataFrame(
        {r: {b: int(count_by_region_c[r].get(b, 0)) for b in buckets_c} for r in regions_c},
        index=buckets_c
    )
    mat_cnt_c.to_csv(outdir / "counts_region_bucket_matrix.csv")

    urows = []
    for r, cmap in unknown_variants.items():
        for raw, c in cmap.items():
            urows.append({
                "region": r,
                "raw_seam": raw,
                "count": int(c),
                "total_length": float(unknown_length[r][raw]),
            })
    pd.DataFrame(urows).sort_values(["region", "count"], ascending=[True, False]).to_csv(
        outdir / "unknown_variants.csv", index=False
    )

    # ---- write final (clumped) outputs ----
    rows_f = [{"seam_final": b, "total_length": float(L), "row_count": int(count_total_f.get(b, 0))}
              for b, L in length_total_f.items()]
    pd.DataFrame(rows_f).sort_values("total_length", ascending=False).to_csv(
        outdir / "lengths_per_bucket_final.csv", index=False
    )

    buckets_f = sorted(length_total_f.keys())
    regions_f = sorted(length_by_region_f.keys())
    mat_len_f = pd.DataFrame(
        {r: {b: float(length_by_region_f[r].get(b, 0.0)) for b in buckets_f} for r in regions_f},
        index=buckets_f
    )
    mat_len_f.to_csv(outdir / "lengths_region_bucket_matrix_final.csv")

    mat_cnt_f = pd.DataFrame(
        {r: {b: int(count_by_region_f[r].get(b, 0)) for b in buckets_f} for r in regions_f},
        index=buckets_f
    )
    mat_cnt_f.to_csv(outdir / "counts_region_bucket_matrix_final.csv")

    # final variants (audit)
    fv_rows = []
    for fb, cmap in final_variants_count.items():
        # prefer most common raw seams first
        for raw, c in cmap.most_common():
            fv_rows.append({
                "seam_final": fb,
                "raw_seam": raw,
                "count": int(c),
                "total_length": float(final_variants_len[fb].get(raw, 0.0)),
            })
    pd.DataFrame(fv_rows).to_csv(outdir / "final_variants.csv", index=False)

    print(f"Wrote canonical + final outputs to {outdir}")

if __name__ == "__main__":
    main()
