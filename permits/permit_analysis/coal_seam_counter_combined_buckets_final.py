# -*- coding: utf-8 -*-
"""
coal_seam_counter_combined14_DoD_GL_FINAL.py

Aggregate coal seams from a permit JSON with:
 - robust aliasing/normalization
 - strat-aware CANONICAL buckets (EKY + Pikeville UE)
 - region-safe de-duplication
 - outputs for both normalized and canonical views
 - histogram (canonical buckets by default)

Feature-level splits (CANONICAL):
 - DoD flag split (Y vs N) for canonical buckets
 - Gully_Land split (G vs L; other/missing tracked separately) for canonical buckets
 - DoD × (G/L) cross-tab: Y_G, Y_L, N_G, N_L (+ other_count to reconcile)

NEW (FINAL clumped buckets; post-canonical):
 - final bucket clumping step (maps multiple canonical buckets into reporting zones)
 - DoD split for final buckets
 - Gully_Land split for final buckets
 - DoD × (G/L) cross-tab for final buckets
 - optional histogram over final buckets via --hist-buckets final

USAGE
-----
python coal_seam_counter_combined14_DoD_GL_FINAL.py INPUT_JSON OUT_COUNTS_CSV OUT_VARIANTS_CSV \
    --dedup-per-feature --hist-top-n 25 --ban "xxx,n/a,none,unknown"

Extra outputs (derived from OUT_COUNTS_CSV stem):
  (canonical)
    *_canonical_counts.csv
    *_canonical_counts_DoD.csv
    *_canonical_counts_GL.csv
    *_canonical_counts_DoD_GL.csv
    *_canonical_region_seam_matrix.csv

  (final)
    *_final_counts.csv
    *_final_counts_DoD.csv
    *_final_counts_GL.csv
    *_final_counts_DoD_GL.csv
    *_final_region_seam_matrix.csv
    *_final_variants.csv

Columns:
  *_canonical_counts_DoD.csv:
    seam_canonical, total_count, DoD_Y, DoD_N

  *_canonical_counts_GL.csv:
    seam_canonical, total_count, GL_G, GL_L, GL_other

  *_canonical_counts_DoD_GL.csv:
    seam_canonical, total_count, Y_G, Y_L, N_G, N_L, other_count

  *_final_counts_DoD.csv:
    seam_final, total_count, DoD_Y, DoD_N

  *_final_counts_GL.csv:
    seam_final, total_count, GL_G, GL_L, GL_other

  *_final_counts_DoD_GL.csv:
    seam_final, total_count, Y_G, Y_L, N_G, N_L, other_count
"""

#!/usr/bin/env python3
import json, re, argparse, sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, Tuple

import pandas as pd

# -----------------------------
# Defaults & helpers
# -----------------------------
DEFAULT_STOPWORDS = [
    "rider","upper","lower","middle","low","little","split","up",
    "no","number","coal","seam","seams","bed","beds"
]

# Small but useful default alias map (extend via CLI/CSV)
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
    # Everything else -- these people can't spell or ever be consistent
    "u e 1":"ue1","u e 2":"ue2","u e 3":"ue3","u.e.1":"ue1","u.e.2":"ue2","u.e.3":"ue3",
    "lower elkhorn":"alma", "hazard no 4":"fireclay", "hazard no 7":"hazard #7", "hazard no 8": "hazard #8",
    "lpo":"peach orchard", "pond creek":"alma", "skylinie #6":"skyline","elkorn #3r":"ue3",
    "elk 3":"ue3","elk 2":"ue2","elk 1":"ue1", "low elkhorn":"alma", "upcedar grv":"cedar grove",
    "lowedr gr":"cedar grove","hazard 4r":"fireclay","hazard no 9":"hazard 9","winifred c":"winifrede",
    "winnifrede":"winifrede", "hazard 8a":"hazard #8", "hazard 7r":"hazard #7", "hazard 9r":"hazard 9",
    "hazard 8r":"hazard #8", "hazard #7r":"hazard 7", "upper elkhorn":"ue1", "elk no 1":"ue1",
    "elkhorn #3r":"ue3", "lower w burg":"whitesburg", "middle w burg":"whitesburg", "upper w burg":"whitesburg",
    "hamilin bottom":"hamlin", "hamilin top":"hamlin", "hazard no 10":"tiptop", "elk no 2":"ue2", "thacker":"ue3",
    "buffalo creek":"adele"
}

# By default, drop obvious junk markers (you can add more via --ban/--ban-file)
DEFAULT_BAN_NORMALIZED = set(["xxx","xx","n/a","na","none","unknown","unk","nil","-","—","--"])

_SPELLED_NUM_WORDS = {
    "one","two","three","four","five","six","seven","eight","nine","ten",
    "first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth"
}
_ROMAN_RE = re.compile(r"^(?=[ivxlcdm]+$)i{0,3}(iv|vi{0,3}|v?i{0,3})?$", re.I)
_ALNUM_TRAILNUM_RE = re.compile(r"^([a-z]+)[0-9]+$", re.I)

def words(s: str):
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", (s or ""))]

def parse_alias_args(alias_args):
    out = {}
    for item in alias_args or []:
        for pair in item.split(","):
            pair = pair.strip()
            if not pair or "=" not in pair:
                continue
            src, tgt = pair.split("=", 1)
            src, tgt = src.strip().lower(), tgt.strip().lower()
            if src and tgt:
                out[src] = tgt
    return out

def load_alias_csv(path: Path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    a = cols.get("alias"); t = cols.get("target")
    if not a or not t:
        raise ValueError("Alias CSV must have columns: alias,target")
    out = {}
    for _, row in df.iterrows():
        src = str(row[a]).strip().lower()
        tgt = str(row[t]).strip().lower()
        if src and tgt:
            out[src] = tgt
    return out

def build_alias_map_tokenized(args):
    raw_map = {} if args.no_default_aliases else dict(DEFAULT_ALIAS_MAP)
    raw_map.update(parse_alias_args(args.alias))
    if args.alias_csv:
        raw_map.update(load_alias_csv(args.alias_csv))
    tok_map = {}
    for src_text, tgt_text in raw_map.items():
        src_tok = words(src_text)
        tgt_tok = words(tgt_text)
        if src_tok and tgt_tok:
            tok_map[tuple(src_tok)] = tgt_tok
    return tok_map

def build_ban_set(args):
    ban = set(DEFAULT_BAN_NORMALIZED)
    if args.ban:
        for token in args.ban.split(","):
            token = token.strip().lower()
            if token:
                ban.add(token)
    if args.ban_file:
        for line in Path(args.ban_file).read_text(encoding="utf-8").splitlines():
            s = line.strip().lower()
            if s:
                ban.add(s)
    return ban

def apply_aliases_phrase(tokens, alias_tok_map):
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

def collapse_numbers(tokens):
    out = []
    for t in tokens:
        tl = t.lower()
        if tl in _SPELLED_NUM_WORDS: 
            continue
        if tl.isdigit() or re.fullmatch(r"\d+[a-z]?", tl): 
            continue
        if _ROMAN_RE.match(tl): 
            continue
        m = _ALNUM_TRAILNUM_RE.match(tl)
        if m:
            alpha = m.group(1)
            if alpha: 
                out.append(alpha)
            continue
        out.append(tl)
    return out

def _compress_adjacent_dups(tokens):
    out, prev = [], None
    for t in tokens:
        if t != prev: 
            out.append(t)
        prev = t
    return out

def _collapse_full_repeat(tokens):
    n = len(tokens)
    if n % 2 == 0:
        half = n // 2
        if tokens[:half] == tokens[half:]:
            return tokens[:half]
    return tokens

def dedupe_alias_expansion(tokens):
    return _compress_adjacent_dups(_collapse_full_repeat(tokens))

def normalize_seam(name: str, stopwords, alias_tok_map,
                   remove_prefix_abbrevs=True,
                   collapse_numbered=True):
    toks = words(name)
    if not toks: 
        return ""
    # strip simple U/L/M/B prefixes like "U Francis"
    if remove_prefix_abbrevs and toks and toks[0] in {"u","l","m","b"}:
        toks = toks[1:]
    if alias_tok_map:
        toks = apply_aliases_phrase(toks, alias_tok_map)
    if collapse_numbered:
        toks = collapse_numbers(toks)
    toks = dedupe_alias_expansion(toks)
    sw = set(w.lower() for w in stopwords)
    toks = [t for t in toks if t not in sw]
    if alias_tok_map:
        toks = apply_aliases_phrase(toks, alias_tok_map)
    toks = dedupe_alias_expansion(toks)
    return " ".join(toks).strip()

def load_json_loose(path: Path):
    txt = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        rows = []
        for line in txt.splitlines():
            line = line.strip()
            if not line: 
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        if rows and isinstance(rows[0], dict):
            return {str(i): r for i, r in enumerate(rows)}
        raise

# ---------------- Region helpers ----------------
REGION_ALIAS_MAP = {
    "breathitt":"BREATHITT","knott":"KNOTT","perry":"PERRY","leslie":"LESLIE","letcher":"LETCHER",
    "pike":"PIKE","floyd":"FLOYD","magoffin":"MAGOFFIN","harlan":"HARLAN",
    "johnson":"JOHNSON","martin":"MARTIN","rowan":"ROWAN","wolfe":"WOLFE",
    "clay":"CLAY","lawrence":"LAWRENCE","mccreary":"MCCREARY","unknown":"UNKNOWN",
}
_ZWSP_RE = re.compile(r"[\u200B-\u200D\uFEFF]")

def _clean_region_string(s):
    s = "" if s is None else str(s)
    s = _ZWSP_RE.sub("", s).replace("\u00A0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def get_region(rec: dict) -> str:
    raw = _clean_region_string(rec.get("region"))
    if not raw:
        return "UNKNOWN"
    key = raw.lower()
    return REGION_ALIAS_MAP.get(key, raw)

def feature_id_for_dedupe(top_key: str, rec: dict) -> str:
    region = get_region(rec)
    for k in (
        "feature_uid","global_uid","global_id","GlobalID","GLOBALID",
        "uid","objectid","OBJECTID","ObjectID",
        "regional_fid","REGIONAL_FID","fid","FID"
    ):
        v = rec.get(k)
        if v not in (None, ""):
            stem = str(v); break
    else:
        stem = str(top_key)
    return f"{region}::{stem}"

# ---------------- Feature-level flags ----------------
def parse_dod_flag(rec: dict) -> str:
    # treat 'P' as 'Y'; everything else as 'N' if missing/weird
    raw_dod = rec.get("DoD")
    if raw_dod is None:
        return "N"
    d = str(raw_dod).strip().upper()
    return "Y" if d in ("Y", "P") else "N"

def parse_gully_land_flag(rec: dict) -> str:
    """
    Returns:
      "G" for gully
      "L" for landslide
      "OTHER" for missing/unknown/'m'/'M'/anything else
    """
    # Be forgiving about key casing/variants
    for k in ("Gully_Land", "gully_land", "GULLY_LAND", "GullyLand", "gullyland"):
        if k in rec:
            raw = rec.get(k)
            break
    else:
        raw = None

    if raw is None:
        return "OTHER"

    s = str(raw).strip()
    if not s:
        return "OTHER"
    c = s[0].upper()

    if c == "G":
        return "G"
    if c == "L":
        return "L"

    # rare 'm' marker (or anything else) — tracked as OTHER
    return "OTHER"

# --------------------------- Canonical seam buckets ---------------------------
# EKY + Pikeville UE mapping; notes include 'direct', 'correlative≈;review', 'ambiguous'.
# IMPORTANT: we normalize tokens for matching, but DO NOT strip numbers here.
HAZ = r'(?:hazard|haz|hz|h)'          # match Haz/Hazard/HZ/H
ELKH = r'(?:elkhorn|elk\s*horn)'
UE   = r'(?:ue|u\.?e\.?)'

CANON_RULES: Tuple[Tuple[re.Pattern, Tuple[str, float, str]], ...] = tuple([
    # H11 / Knob / PR5 (Princess No. 5). Include Skyline / Richardson / 5 Block. Clarion ≈.
    (re.compile(rf'\b({HAZ})\s*#?\s*11\b|\bknob\b|\bprincess\s*(?:no\.?\s*)?5\b|\bpr\s*5\b|\b5\s*block\b|\bblock\s*5\b|\bskyline\b|\brichardson\b', re.I),
        ('H11_Knob', 0.95, 'direct')),
    (re.compile(r'\bclarion\b', re.I),
        ('H11_Knob', 0.70, 'correlative≈;review')),

    # H10 Tiptop
    (re.compile(rf'\b({HAZ})\s*#?\s*10\b|\btip[ -]?top\b', re.I),
        ('H10_Tiptop', 0.95, 'direct')),

    # H9 Broas / Hindman / Stockton (+ upper/lower variants)
    (re.compile(rf'\b({HAZ})\s*#?\s*9\b|\bbroas\b|\bhindman\b|\bstockton\b|\bupper\s*broas\b|\blower\s*broas\b', re.I),
        ('H9_Broas_Stockton', 0.90, 'direct')),

    # H8 Francis (Mud seam) / Peach Orchard / Coalburg
    (re.compile(rf'\b({HAZ})\s*#?\s*8\b|\bfrancis\b|\bmud\s*seam\b|\bpeach\s*orchard\b|\bcoalburg\b', re.I),
        ('H8_Francis', 0.85, 'direct/corr')),

    # H7 High Splint (Lower Peach Orchard)
    (re.compile(rf'\b({HAZ})\s*#?\s*7\b|\bhigh\s*splint\b|\blower\s*peach\s*orchard\b', re.I),
        ('H7_HighSplint', 0.90, 'direct')),

    # H6 Prater / Adele; Winifrede (WV correlative) ≈
    (re.compile(rf'\b({HAZ})\s*#?\s*6\b|\bprater\b|\badele\b', re.I),
        ('H6_Prater_Adele', 0.90, 'direct')),
    (re.compile(r'\bwinifrede\b', re.I),
        ('H6_Prater_Adele', 0.75, 'WV-correlative≈;review')),

    # H5A Leatherwood (also the default for bare "Hazard" / "Haz 5")
    # Accept compact forms like "h5a", "haz5a", and spaced "haz 5a", plus "haz 5".
    (re.compile(rf'\b(?:{HAZ})?\s*#?\s*5\s*-?\s*a\b|\b(?:{HAZ})?\s*#?\s*5a\b|\b(?:{HAZ})\s*#?\s*5\b|\bleatherwood\b', re.I),
        ('H5A_Leatherwood', 0.90, 'direct')),

    # H4 Fire Clay (Jackrock/Dean)
    (re.compile(rf'\b({HAZ})\s*#?\s*4\b|\bfire\s*clay\b|\bjackrock\b|\bdean(?!\w)\b', re.I),
        ('H4_FireClay', 0.95, 'direct')),

    # Hyden beds (explicit)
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

    # Princess higher numbers (rare but seen)
    (re.compile(rf'\b({HAZ})\s*#?\s*12\b|\bprincess\s*(?:no\.?\s*)?6\b|\bpr\s*6\b', re.I),
        ('H12_Pr6', 0.85, 'direct/rare')),
    (re.compile(rf'\b({HAZ})\s*#?\s*13\b|\bprincess\s*(?:no\.?\s*)?7\b|\bpr\s*7\b', re.I),
        ('H13_Pr7', 0.70, 'direct/rare')),

    # Pikeville Fm. – Upper Elkhorn & companions
    # UE3 / Van Lear / Cedar Grove / Campbell Creek + "Elkhorn #3"
    (re.compile(rf'\bvan\s*lear\b|\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?3\b|\b{UE}\s*-?\s*3\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?3\b|\bcedar\s*grove\b|\bcampbell\s*creek\b', re.I),
        ('Pike_UE3_VanLear', 0.92, 'direct/corr')),
    # UE2 / Grassy + "Elkhorn #2"
    (re.compile(rf'\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?2\b|\b{UE}\s*-?\s*2\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?2\b|\bgrassy\b', re.I),
        ('Pike_UE2_Grassy', 0.92, 'direct')),
    # UE1 / Alma + "Elkhorn #1" + Jellico≈
    (re.compile(rf'\balma\b|\bupper\s*elkhorn\s*(?:no\.?\s*|#\s*)?1\b|\b{UE}\s*-?\s*1\b|\b{ELKH}\s*(?:no\.?\s*|#\s*)?1\b', re.I),
        ('Pike_UE1_Alma', 0.92, 'direct')),
    (re.compile(r'\bjellico\b', re.I),
        ('Pike_UE1_Alma', 0.70, 'Upper Cumberland correlative≈;review')),
    # Amburgy / Williamson (zone equivalence)
    (re.compile(r'\bamburg(?:y|ey)\b|\bamburgy\b|\bwilliamson\b', re.I),
        ('Pike_Amburgy_Williamson', 0.90, 'direct/zone')),

    # “Upper Elkhorn” without number → ambiguous Pikeville UE bucket
    (re.compile(r'\bupper\s*elkhorn\b(?!\s*(?:no\.?|#)?\s*\d)\b', re.I),
        ('Pike_UE_ambiguous', 0.50, 'ambiguous; needs number')),

    # Legacy very-low Hazard numbers (old usage in Hyden Fm.)
    (re.compile(rf'\b({HAZ})\s*#?\s*3\b', re.I), ('Legacy_H3', 0.40, 'likely Whitesburg;review')),
    (re.compile(rf'\b({HAZ})\s*#?\s*2\b', re.I), ('Legacy_H2', 0.40, 'likely Hamlin;review')),
    (re.compile(rf'\b({HAZ})\s*#?\s*1\b', re.I), ('Legacy_H1', 0.40, 'likely Copland/Taylor;review')),
])

def canonicalize_seam(raw_name: str, alias_tok_map=None) -> Dict[str, object]:
    s = (raw_name or "").strip()
    toks = words(s)
    if alias_tok_map:
        toks = apply_aliases_phrase(toks, alias_tok_map)
    s_norm = " ".join(toks)  # keep numbers/letters as-is for patterns like h5a
    for pat, out in CANON_RULES:
        if pat.search(s_norm):
            return {"canonical": out[0], "confidence": out[1], "note": out[2], "raw": s}
    # Bare "Hazard"/"Haz"/"HZ"/"H" → map to H5A_Leatherwood per policy
    if re.fullmatch(r'\s*(?:hazard|haz|hz|h)\s*', s_norm, flags=re.I):
        return {"canonical": "H5A_Leatherwood", "confidence": 0.8, "note": "bare Hazard→H5A policy", "raw": s}
    return {"canonical": "UNKNOWN", "confidence": 0.0, "note": "no match", "raw": s}

# ---------------- Final bucket clumping (post-canonical) ----------------
# This is a LAST-PASS rewrite of canonical buckets for reporting / aggregation.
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

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser(
        description="Aggregate coal seams with robust aliasing, region-safe dedup, histogram, canonical buckets, and splits by DoD and Gully/Landslide flags (plus FINAL clumped buckets)."
    )
    ap.add_argument("input_json", type=Path)
    ap.add_argument("out_counts_csv", type=Path)
    ap.add_argument("out_variants_csv", type=Path)

    ap.add_argument("--stopwords", default=",".join(DEFAULT_STOPWORDS))
    ap.add_argument("--keep-prefix-abbrevs", action="store_true")
    ap.add_argument("--keep-numbered", action="store_true")
    ap.add_argument("--dedup-per-feature", action="store_true")

    ap.add_argument("--alias", action="append")
    ap.add_argument("--alias-csv", type=Path)
    ap.add_argument("--no-default-aliases", action="store_true")
    ap.add_argument("--ban", default="")
    ap.add_argument("--ban-file", type=Path)

    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--hist-top-n", type=int, default=20)
    ap.add_argument("--hist-rotate", type=float, default=90.0)
    ap.add_argument("--hist-buckets", choices=["canonical","final","normalized"], default="canonical",
                    help="Histogram uses canonical buckets (default), final clumped buckets, or normalized strings.")
    ap.add_argument("--no-region-seg", action="store_true")

    ap.add_argument("--debug-region-totals", action="store_true")

    args = ap.parse_args()

    stopwords = [w.strip() for w in args.stopwords.split(",") if w.strip()]
    alias_tok_map = build_alias_map_tokenized(args)
    ban_set = build_ban_set(args)
    db = load_json_loose(args.input_json)

    # normalized outputs (legacy)
    counts_total = Counter()
    counts_by_region = defaultdict(Counter)
    variants = defaultdict(Counter)
    seen_per_feature = defaultdict(set) if args.dedup_per_feature else None

    # canonical outputs
    canon_counts_total = Counter()
    canon_counts_by_region = defaultdict(Counter)
    canon_variants = defaultdict(Counter)
    seen_per_feature_canon = defaultdict(set) if args.dedup_per_feature else None

    # canonical bucket × DoD flag counts
    canon_dod_counts = defaultdict(Counter)

    # canonical bucket × Gully_Land counts
    canon_gl_counts = defaultdict(Counter)

    # canonical bucket × (DoD × (G/L)) cross-tab
    canon_dod_gl_counts = defaultdict(Counter)

    # final outputs (post-canonical clumping)
    final_counts_total = Counter()
    final_counts_by_region = defaultdict(Counter)
    final_variants = defaultdict(Counter)
    seen_per_feature_final = defaultdict(set) if args.dedup_per_feature else None

    # final bucket × DoD flag counts
    final_dod_counts = defaultdict(Counter)

    # final bucket × Gully_Land counts
    final_gl_counts = defaultdict(Counter)

    # final bucket × (DoD × (G/L)) cross-tab
    final_dod_gl_counts = defaultdict(Counter)

    # ---------- scan ----------
    for top_key, rec in (db or {}).items():
        if not isinstance(rec, dict):
            continue

        region = get_region(rec)  # normalized (e.g., PERRY)
        feature_key = feature_id_for_dedupe(str(top_key), rec)
        permits = (rec or {}).get("permits") or {}
        if not isinstance(permits, dict):
            continue

        # Feature-level flags
        dod_flag = parse_dod_flag(rec)              # "Y" / "N"
        gl_flag  = parse_gully_land_flag(rec)       # "G" / "L" / "OTHER"

        for p in permits.values():
            seams = (p or {}).get("Coal Seams") or []
            if not isinstance(seams, list):
                continue

            for seam in seams:
                raw_name = (seam or {}).get("Name", "")
                if not raw_name:
                    continue

                # ----- normalized key (legacy) -----
                key = normalize_seam(
                    raw_name,
                    stopwords=stopwords,
                    alias_tok_map=alias_tok_map,
                    remove_prefix_abbrevs=(not args.keep_prefix_abbrevs),
                    collapse_numbered=(not args.keep_numbered)
                )
                if not key:
                    continue
                if key.lower() in ban_set:
                    continue

                if seen_per_feature is not None:
                    if key in seen_per_feature[feature_key]:
                        variants[key][raw_name.strip()] += 1
                    else:
                        seen_per_feature[feature_key].add(key)
                        counts_total[key] += 1
                        counts_by_region[region][key] += 1
                        variants[key][raw_name.strip()] += 1
                else:
                    counts_total[key] += 1
                    counts_by_region[region][key] += 1
                    variants[key][raw_name.strip()] += 1

                # ----- canonical bucket -----
                c = canonicalize_seam(raw_name, alias_tok_map=alias_tok_map)
                ckey = c.get("canonical")

                if seen_per_feature_canon is not None:
                    if ckey in seen_per_feature_canon[feature_key]:
                        canon_variants[ckey][raw_name.strip()] += 1
                    else:
                        seen_per_feature_canon[feature_key].add(ckey)

                        # Count once per feature×canonical bucket
                        canon_counts_total[ckey] += 1
                        canon_counts_by_region[region][ckey] += 1
                        canon_variants[ckey][raw_name.strip()] += 1

                        canon_dod_counts[ckey][dod_flag] += 1
                        canon_gl_counts[ckey][gl_flag] += 1
                        if gl_flag in ("G", "L"):
                            canon_dod_gl_counts[ckey][f"{dod_flag}_{gl_flag}"] += 1
                else:
                    canon_counts_total[ckey] += 1
                    canon_counts_by_region[region][ckey] += 1
                    canon_variants[ckey][raw_name.strip()] += 1

                    canon_dod_counts[ckey][dod_flag] += 1
                    canon_gl_counts[ckey][gl_flag] += 1
                    if gl_flag in ("G", "L"):
                        canon_dod_gl_counts[ckey][f"{dod_flag}_{gl_flag}"] += 1

                # ----- final (post-canonical) clumped bucket -----
                fkey = final_bucket_clump(ckey)

                if seen_per_feature_final is not None:
                    if fkey in seen_per_feature_final[feature_key]:
                        final_variants[fkey][raw_name.strip()] += 1
                    else:
                        seen_per_feature_final[feature_key].add(fkey)

                        # Count once per feature×final bucket
                        final_counts_total[fkey] += 1
                        final_counts_by_region[region][fkey] += 1
                        final_variants[fkey][raw_name.strip()] += 1

                        final_dod_counts[fkey][dod_flag] += 1
                        final_gl_counts[fkey][gl_flag] += 1
                        if gl_flag in ("G", "L"):
                            final_dod_gl_counts[fkey][f"{dod_flag}_{gl_flag}"] += 1
                else:
                    final_counts_total[fkey] += 1
                    final_counts_by_region[region][fkey] += 1
                    final_variants[fkey][raw_name.strip()] += 1

                    final_dod_counts[fkey][dod_flag] += 1
                    final_gl_counts[fkey][gl_flag] += 1
                    if gl_flag in ("G", "L"):
                        final_dod_gl_counts[fkey][f"{dod_flag}_{gl_flag}"] += 1

    # ---- Debug & matrix CSV (helps verify regions) ----
    region_totals = {r: sum(c.values()) for r, c in counts_by_region.items()}
    if args.debug_region_totals:
        print("Region totals (desc):", sorted(region_totals.items(), key=lambda kv: -kv[1])[:50])
        if region_totals.get("UNKNOWN", 0) > 0:
            print("⚠️ Some records fell into 'UNKNOWN' — check region values.", file=sys.stderr)

    # -------------------- Write normalized outputs --------------------
    pd.DataFrame(
        [{"seam_normalized": k, "count": v} for k, v in counts_total.most_common()]
    ).to_csv(args.out_counts_csv, index=False)

    rows = []
    for key, varmap in variants.items():
        for raw, c in varmap.most_common():
            rows.append({"seam_normalized": key, "raw_variant": raw, "count": c})
    pd.DataFrame(rows).to_csv(args.out_variants_csv, index=False)

    # region×seam matrix (normalized)
    try:
        wide = pd.DataFrame(counts_by_region).fillna(0).astype(int)
        mx_csv = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_region_seam_matrix.csv")
        wide.to_csv(mx_csv)
    except Exception as e:
        print(f"(Non-fatal) Could not write region×seam matrix: {e}", file=sys.stderr)

    # -------------------- Write canonical outputs --------------------
    canon_counts_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_canonical_counts.csv")
    pd.DataFrame(
        [{"seam_canonical": k, "count": v} for k, v in canon_counts_total.most_common()]
    ).to_csv(canon_counts_path, index=False)

    # Canonical counts with DoD Y/N split
    rows_dod = []
    for k, total in canon_counts_total.most_common():
        dod_counter = canon_dod_counts.get(k, Counter())
        rows_dod.append({
            "seam_canonical": k,
            "total_count": int(total),
            "DoD_Y": int(dod_counter.get("Y", 0)),
            "DoD_N": int(dod_counter.get("N", 0)),
        })
    dod_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_canonical_counts_DoD.csv")
    pd.DataFrame(rows_dod).to_csv(dod_path, index=False)

    # Canonical counts with Gully/Landslide split
    rows_gl = []
    for k, total in canon_counts_total.most_common():
        gl_counter = canon_gl_counts.get(k, Counter())
        rows_gl.append({
            "seam_canonical": k,
            "total_count": int(total),
            "GL_G": int(gl_counter.get("G", 0)),
            "GL_L": int(gl_counter.get("L", 0)),
            "GL_other": int(gl_counter.get("OTHER", 0)),
        })
    gl_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_canonical_counts_GL.csv")
    pd.DataFrame(rows_gl).to_csv(gl_path, index=False)

    # Canonical DoD × (G/L) cross-tab + other_count for reconciliation
    rows_dod_gl = []
    for k, total in canon_counts_total.most_common():
        ctab = canon_dod_gl_counts.get(k, Counter())
        y_g = int(ctab.get("Y_G", 0))
        y_l = int(ctab.get("Y_L", 0))
        n_g = int(ctab.get("N_G", 0))
        n_l = int(ctab.get("N_L", 0))
        other = int(total) - (y_g + y_l + n_g + n_l)

        rows_dod_gl.append({
            "seam_canonical": k,
            "total_count": int(total),
            "Y_G": y_g,
            "Y_L": y_l,
            "N_G": n_g,
            "N_L": n_l,
            "other_count": other,  # missing/other Gully_Land (incl 'm') or other weirdness
        })
    dod_gl_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_canonical_counts_DoD_GL.csv")
    pd.DataFrame(rows_dod_gl).to_csv(dod_gl_path, index=False)

    # Canonical variants
    rows_c = []
    for key, varmap in canon_variants.items():
        for raw, c in varmap.most_common():
            rows_c.append({"seam_canonical": key, "raw_variant": raw, "count": c})
    pd.DataFrame(rows_c).to_csv(
        args.out_variants_csv.with_name(args.out_variants_csv.stem + "_canonical_variants.csv"), index=False
    )

    # region×seam matrix (canonical)
    try:
        wide_c = pd.DataFrame(canon_counts_by_region).fillna(0).astype(int)
        mx_csv_c = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_canonical_region_seam_matrix.csv")
        wide_c.to_csv(mx_csv_c)
    except Exception as e:
        print(f"(Non-fatal) Could not write canonical region×seam matrix: {e}", file=sys.stderr)

    # -------------------- Write final (clumped) outputs --------------------
    final_counts_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_final_counts.csv")
    pd.DataFrame(
        [{"seam_final": k, "count": v} for k, v in final_counts_total.most_common()]
    ).to_csv(final_counts_path, index=False)

    # Final counts with DoD Y/N split
    rows_fdod = []
    for k, total in final_counts_total.most_common():
        dod_counter = final_dod_counts.get(k, Counter())
        rows_fdod.append({
            "seam_final": k,
            "total_count": int(total),
            "DoD_Y": int(dod_counter.get("Y", 0)),
            "DoD_N": int(dod_counter.get("N", 0)),
        })
    final_dod_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_final_counts_DoD.csv")
    pd.DataFrame(rows_fdod).to_csv(final_dod_path, index=False)

    # Final counts with Gully/Landslide split
    rows_fgl = []
    for k, total in final_counts_total.most_common():
        gl_counter = final_gl_counts.get(k, Counter())
        rows_fgl.append({
            "seam_final": k,
            "total_count": int(total),
            "GL_G": int(gl_counter.get("G", 0)),
            "GL_L": int(gl_counter.get("L", 0)),
            "GL_other": int(gl_counter.get("OTHER", 0)),
        })
    final_gl_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_final_counts_GL.csv")
    pd.DataFrame(rows_fgl).to_csv(final_gl_path, index=False)

    # Final DoD × (G/L) cross-tab + other_count
    rows_fdod_gl = []
    for k, total in final_counts_total.most_common():
        ctab = final_dod_gl_counts.get(k, Counter())
        y_g = int(ctab.get("Y_G", 0))
        y_l = int(ctab.get("Y_L", 0))
        n_g = int(ctab.get("N_G", 0))
        n_l = int(ctab.get("N_L", 0))
        other = int(total) - (y_g + y_l + n_g + n_l)

        rows_fdod_gl.append({
            "seam_final": k,
            "total_count": int(total),
            "Y_G": y_g,
            "Y_L": y_l,
            "N_G": n_g,
            "N_L": n_l,
            "other_count": other,
        })
    final_dod_gl_path = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_final_counts_DoD_GL.csv")
    pd.DataFrame(rows_fdod_gl).to_csv(final_dod_gl_path, index=False)

    # Final variants
    rows_fv = []
    for key, varmap in final_variants.items():
        for raw, c in varmap.most_common():
            rows_fv.append({"seam_final": key, "raw_variant": raw, "count": c})
    pd.DataFrame(rows_fv).to_csv(
        args.out_variants_csv.with_name(args.out_variants_csv.stem + "_final_variants.csv"), index=False
    )

    # region×seam matrix (final)
    try:
        wide_f = pd.DataFrame(final_counts_by_region).fillna(0).astype(int)
        mx_csv_f = args.out_counts_csv.with_name(args.out_counts_csv.stem + "_final_region_seam_matrix.csv")
        wide_f.to_csv(mx_csv_f)
    except Exception as e:
        print(f"(Non-fatal) Could not write final region×seam matrix: {e}", file=sys.stderr)

    # -------------------- Print outputs --------------------
    print(f"Wrote {args.out_counts_csv} and {args.out_variants_csv}")
    print(f"Canonical counts: {canon_counts_path}")
    print(f"Canonical DoD summary: {dod_path}")
    print(f"Canonical Gully/Landslide summary: {gl_path}")
    print(f"Canonical DoD×(G/L) cross-tab: {dod_gl_path}")
    print(f"Final (clumped) counts: {final_counts_path}")
    print(f"Final (clumped) DoD summary: {final_dod_path}")
    print(f"Final (clumped) Gully/Landslide summary: {final_gl_path}")
    print(f"Final (clumped) DoD×(G/L) cross-tab: {final_dod_gl_path}")

    # ------------- Plot -------------
    if args.no_plot:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        excluded = {"UNKNOWN","Pike_UE_ambiguous","Legacy_H1","Legacy_H2","Legacy_H3"}

        # Choose which bucket set to chart
        if args.hist_buckets == "canonical":
            items = [(k, v) for k, v in canon_counts_total.items() if k not in excluded and v > 0]
            label = "Canonical bucket"
            region_matrix = canon_counts_by_region

        elif args.hist_buckets == "final":
            items = [(k, v) for k, v in final_counts_total.items() if k not in excluded and v > 0]
            label = "Final (clumped) bucket"
            region_matrix = final_counts_by_region

        else:
            items = list(counts_total.items())
            label = "Normalized seam"
            region_matrix = counts_by_region

        if not items:
            return

        df_total = pd.DataFrame(items, columns=["bucket","count"]).set_index("bucket").sort_values("count", ascending=False)
        if args.hist_top_n and args.hist_top_n > 0:
            df_total = df_total.head(int(args.hist_top_n))

        regions = sorted(region_matrix.keys())
        mat = pd.DataFrame(region_matrix).fillna(0).astype(int)
        mat = mat.loc[df_total.index.intersection(mat.index)]  # align to chosen bucket order

        stack_by_region = (not args.no_region_seg) and (len(regions) > 1)
        fig, ax = plt.subplots(figsize=(12, 6))

        if stack_by_region and not mat.empty:
            bottom = np.zeros(len(df_total))
            order = [r for r in regions if r in mat.columns]
            for r in order:
                vals = mat.loc[df_total.index, r].values if r in mat.columns else np.zeros(len(df_total))
                ax.bar(df_total.index, vals, bottom=bottom, label=r)
                bottom = bottom + vals
            ax.legend(loc="upper right", ncol=2, fontsize=8)
        else:
            ax.bar(df_total.index, df_total["count"].values)

        ax.set_xlabel(label)
        ax.set_ylabel("Count")
        ax.set_title(f"{label} counts" + (" (stacked by region)" if stack_by_region else ""))
        ax.set_xticklabels(df_total.index, rotation=args.hist_rotate, ha="right")
        fig.tight_layout()
        out_png = args.out_counts_csv.with_name(
            args.out_counts_csv.stem + (
                f"_{args.hist_buckets}_hist_by_region.png" if stack_by_region else f"_{args.hist_buckets}_hist.png"
            )
        )
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        print(f"Wrote histogram {out_png}")

    except Exception as e:
        print(f"Could not create histogram (non-fatal): {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
