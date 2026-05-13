#!/usr/bin/env python3
"""
compare_dod_effects_winsor_stratified_robust.py

Adds robustness checks:
  --perm N                  # permutation test (shuffle DoD within strata) with N shuffles
  --perm-strata region,type_label   # comma-separated strata for permutation (default)
  --boot N                  # bootstrap with noise (N replicates) within strata
  --noise-frac 0.10         # magnitude of noise (10% in log-space by default)
  --noise-mode log|absolute # perturbation mode (default: log = multiplicative)
  --loo-region              # leave-one-region-out analysis
  --loo-type                # leave-one-type-out analysis

Keeps your existing outputs (plots + deltas), plus writes:
  <pref>_permtest.csv
  <pref>_bootstrap_noise.csv
  <pref>_bootstrap_noise_summary.csv
  <pref>_loo_region.csv (if requested)
  <pref>_loo_type.csv   (if requested)
"""

from pathlib import Path
import argparse, itertools, sys, re, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- SciPy for stats ----
from scipy.stats import mannwhitneyu, kruskal, rankdata

# ===================== CONFIG YOU CAN EDIT =====================

plt.rcParams.update({
    "font.family": "Helvetica Light",   # or "DejaVu Sans", "Calibri", etc.
    "font.size": 10
})
# Keep text editable in SVG (optional but handy)
import matplotlib as mpl
mpl.rcParams["svg.fonttype"] = "none"

# Metric column defaults (override with --col if yours differ)
DEFAULT_COL = {
    "Drainage_area_fd8": "max10_2",
    "Slope":             "med10_2",
    "SPI":               "mean20_1",
    "TWI":               "mean20_1",
}

REGION_COL   = "region"
TYPE_COL     = "Gully_Type"
DEFAULT_CMAP = "tab10"

# Optional: hardcode per-region DoD columns (case-insensitive match to headers)
HARD_CODED_DOD_MAP = {
    # "democrat": ["DoD_2_1", "DoD_3_2"],
    # "rural":    ["DoD", "DoD_3_2"],
    # "tiptop":   ["DoD_1_2", "DoD_2_3"],
    # "jamboree": ["DoD"],
    # "rowdy":    ["DoD_1_2", "DoD_2_3"],
    # "hippo":    ["DoD_3_2"],
}

DEFAULT_P_AS_Y = True

# Canonical gully types
CANON_TYPES = {"Drainage", "Road", "Side", "BO", "Fill", "Toe"}
TYPE_ALIAS_MAP = {
    "drainage": "Drainage", "drain": "Drainage", "ditch": "Drainage", "culvert": "Drainage",
    "road": "Road", "rd": "Road", "haulroad": "Road",
    "side": "Side", "sideslope": "Side", "sidehill": "Side",
    "bo": "BO", "breakout": "BO", "blowout": "BO",
    "fill": "Fill", "valleyfill": "Fill", "fillface": "Fill",
    "toe": "Toe", "toeslope": "Toe",
}
EMPTY_TOKENS = {"", "na", "n/a", "none", "null", "nan", "n.a.", ".", "-", "--", " "}

# ===========================================================

_ZW = re.compile(r'[\u200B-\u200D\uFEFF]')
_CTRL = re.compile(r'[\x00-\x1f\x7f]')

def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = _ZW.sub("", s)
    s = _CTRL.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def casefolded(s: str) -> str:
    return clean_text(s).casefold()

def find_col_case(df: pd.DataFrame, desired: str) -> str:
    want = desired.casefold()
    for c in df.columns:
        if str(c).casefold() == want:
            return c
    raise SystemExit(f"Column '{desired}' not found. Available: {list(df.columns)}")

def resolve_existing_cols_case(df: pd.DataFrame, names):
    lowmap = {str(c).casefold(): c for c in df.columns}
    return [lowmap.get(str(n).casefold()) for n in (names or []) if lowmap.get(str(n).casefold()) is not None]

# ---- DoD flag normalization ----
def normalize_flag(v):
    if pd.isna(v): return None
    s = clean_text(str(v)).strip().strip('"\'')
    if not s: return None
    t = s.casefold()
    if t in {"y", "yes", "true", "t", "1"}: return "Y"
    if t in {"n", "no", "false", "f", "0"}: return "N"
    if t in {"p", "prob", "partial", "maybe"}: return "P"
    first = next((ch for ch in t if ch.isalpha()), "")
    if first in {"y","n","p"}: return first.upper()
    return None

_DOD_PAT = re.compile(r"""^\s*dod(?:[\s_\-]*(\d+)(?:[\s_\-]*|(?:\s*to\s*))(\d+))?\s*$""", re.IGNORECASE)
def looks_like_dod_col(name: str) -> bool:
    return bool(_DOD_PAT.match(str(name)))

def col_has_flaglike_values(series: pd.Series, sample=400) -> bool:
    vals = series.dropna().astype(str).head(sample).tolist()
    if not vals: return False
    ok = sum(1 for v in vals if normalize_flag(v) in {"Y","N","P"})
    return ok >= max(3, int(0.08 * len(vals)))

def autodetect_dod_cols(df: pd.DataFrame, preferred=None, debug=False):
    cols = list(df.columns)
    resolved_pref = resolve_existing_cols_case(df, preferred or [])
    autos = [c for c in cols if looks_like_dod_col(c)]
    merged = []
    for c in itertools.chain(resolved_pref, autos):
        if c not in merged:
            merged.append(c)
    kept = [c for c in merged if col_has_flaglike_values(df[c])]
    if debug:
        print("[DEBUG] autodetect candidates:", merged, file=sys.stderr)
        print("[DEBUG] autodetect kept:", kept, file=sys.stderr)
    return kept

def build_region_dod_lists(df_full: pd.DataFrame, region_series: pd.Series,
                           hard_map: dict, default_cols: list, debug=False):
    hard_norm = {casefolded(k): v for k, v in (hard_map or {}).items()}
    per_region_cols, all_needed = {}, set()
    for r in sorted(set(region_series)):
        r_norm = casefolded(r)
        want = hard_norm.get(r_norm, [])
        cols_for_r = resolve_existing_cols_case(df_full, want)
        use_cols = cols_for_r if cols_for_r else default_cols
        per_region_cols[r_norm] = use_cols
        all_needed.update(use_cols)
        if debug:
            print(f"[DEBUG] region '{r}' → DoD cols:", use_cols, file=sys.stderr)
            if want and not cols_for_r:
                print(f"[DEBUG]   (WARN) hardcoded names for '{r}' not found: {want}", file=sys.stderr)
    return per_region_cols, all_needed

def make_dod_group_per_region(df: pd.DataFrame, df_full: pd.DataFrame, region_col_display: str,
                              per_region_cols: dict, all_needed_cols: set,
                              p_as_y=True, drop_no_info=True, debug=False):
    norm_map = {}
    for c in all_needed_cols:
        norm_c = f"__norm_{c}"
        df[norm_c] = df_full[c].apply(normalize_flag) if c in df_full.columns else np.nan
        norm_map[c] = norm_c
    df["__region_norm"] = df[region_col_display].astype(str).apply(casefolded)
    def decide(row):
        cols = per_region_cols.get(row["__region_norm"], [])
        if not cols:
            return np.nan
        vals = [row.get(norm_map[c]) for c in cols if c in norm_map]
        known = [v for v in vals if v in {"Y","N","P"}]
        if any(v == "Y" for v in known): return "Y"
        if p_as_y and any(v == "P" for v in known): return "Y"
        if any(v == "N" for v in known): return "N"
        return np.nan
    g = df.apply(decide, axis=1)
    if not drop_no_info:
        g = g.fillna("N")
    return g

# ---- Type canonicalization ----
def load_data(csv_path: Path, region_col: str, type_col: str, value_col: str, debug=False) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rcol = find_col_case(df, region_col)
    tcol = find_col_case(df, type_col)
    vcol = find_col_case(df, value_col)
    df = df.rename(columns={rcol: "region"})
    df["region"] = df["region"].astype(str).apply(clean_text)
    df["region_norm"] = df["region"].astype(str).apply(casefolded)
    df["value"] = pd.to_numeric(df[vcol], errors="coerce")

    STRIP_CHARS = "\"'`“”‘’[](){}"
    def _key(s: str) -> str:
        s = clean_text(s).strip(STRIP_CHARS).casefold()
        return re.sub(r"[^a-z0-9]+", "", s)

    def normalize_type_cell(x):
        if pd.isna(x): return np.nan
        raw = str(x)
        s = clean_text(raw).strip(STRIP_CHARS)
        if not s: return np.nan
        k = _key(s)
        if k in EMPTY_TOKENS: return np.nan
        if s in CANON_TYPES: return s
        if k in TYPE_ALIAS_MAP: return TYPE_ALIAS_MAP[k]
        if "drain" in k or "ditch" in k or "culvert" in k: return "Drainage"
        if "road" in k or k == "rd" or "haulroad" in k:   return "Road"
        if "side" in k or "sideslope" in k:               return "Side"
        if k == "bo" or "breakout" in k or "blowout" in k:return "BO"
        if "fill" in k:                                   return "Fill"
        if "toe" in k:                                    return "Toe"
        return np.nan

    df["type_norm"]  = df[tcol].apply(normalize_type_cell)
    out = df.dropna(subset=["value", "type_norm"]).copy()
    out["type_label"] = out["type_norm"]
    if debug:
        sys.stderr.write(f"[DEBUG] Regions ({len(out['region'].unique())}): {sorted(out['region'].unique())}\n")
    return out

# ---- Plot helpers ----
def color_list(cmap_name, n, reverse=False):
    cmap = plt.get_cmap(cmap_name)
    if reverse and hasattr(cmap, "reversed"): cmap = cmap.reversed()
    xs = np.linspace(0.1, 0.9, n) if n > 1 else np.array([0.5])
    return [cmap(x) for x in xs]

def annotate_ns(ax, positions, arrays, fontsize=9, logy=False):
    ymin, ymax = ax.get_ylim()
    for x, vals in zip(positions, arrays):
        n = len(vals)
        if n == 0: continue
        try:
            q3 = np.percentile(vals, 75)
        except Exception:
            q3 = ymin + 0.8*(ymax - ymin)
        y_text = (q3 * 1.05) if (logy and q3 > 0) else (q3 + 0.02*(ymax - ymin))
        ax.text(x, y_text, f"n={n}", ha="center", va="bottom", fontsize=fontsize)

def two_color_boxes(ax, dataA, dataB, posA, posB, width, colorA, colorB, edge="black", alpha=0.9, no_fliers=False):
    kw = dict(widths=width, showfliers=not no_fliers, whis=1.5, patch_artist=True)
    bpA = ax.boxplot(dataA, positions=posA, **kw)
    bpB = ax.boxplot(dataB, positions=posB, **kw)
    for box in bpA["boxes"]: box.set(facecolor=colorA, edgecolor=edge, alpha=alpha, linewidth=1.1)
    for box in bpB["boxes"]: box.set(facecolor=colorB, edgecolor=edge, alpha=alpha, linewidth=1.1)
    for med in bpA["medians"]+bpB["medians"]: med.set(color="black", linewidth=1.2)
    for w in bpA["whiskers"]+bpB["whiskers"]+bpA["caps"]+bpB["caps"]:
        w.set(color=edge, linewidth=1.0)

def compare_overall(df, out_png, metric_label, logy=False, dpi=150, no_fliers=False, cmap=DEFAULT_CMAP):
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=dpi)
    colors = color_list(cmap, 2)
    dataY = [df.loc[df["DoD_group"]=="Y","value"].dropna().values]
    dataN = [df.loc[df["DoD_group"]=="N","value"].dropna().values]
    two_color_boxes(ax, dataN, dataY, [0.9], [1.1], 0.15, colors[0], colors[1], no_fliers=no_fliers)
    ax.set_xticks([1.0]); ax.set_xticklabels(["All gullies"])
    ax.set_ylabel(metric_label)
    if logy: ax.set_yscale("log"); ax.set_ylabel(f"{metric_label} (log)")
    annotate_ns(ax, [0.9, 1.1], [dataN[0], dataY[0]], fontsize=9, logy=logy)
    ax.legend([plt.Line2D([0],[0], lw=8, color=colors[0]), plt.Line2D([0],[0], lw=8, color=colors[1])],
              ["DoD=N", "DoD=Y"], frameon=True, loc="best")
    ax.set_title("Overall: DoD N vs Y")
    plt.tight_layout(); fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)

def compare_by_region(df, out_png, metric_label, logy=False, dpi=150, no_fliers=False, cmap=DEFAULT_CMAP):
    regions = sorted(df["region"].astype(str).unique()); R = len(regions)
    fig, ax = plt.subplots(figsize=(min(max(0.9*R, 7), 24), 6), dpi=dpi)
    colors = color_list(cmap, 2); centers = np.arange(1, R+1); offset = 0.12
    dataN, dataY = [], []
    for r in regions:
        d = df[df["region"]==r]
        dataN.append(d.loc[d["DoD_group"]=="N","value"].dropna().values)
        dataY.append(d.loc[d["DoD_group"]=="Y","value"].dropna().values)
    two_color_boxes(ax, dataN, dataY, centers-offset, centers+offset, 0.18, colors[0], colors[1], no_fliers=no_fliers)
    ax.set_xticks(centers); ax.set_xticklabels(regions, rotation=45, ha="right")
    ax.set_xlabel("Region"); ax.set_ylabel(metric_label)
    if logy: ax.set_yscale("log"); ax.set_ylabel(f"{metric_label} (log)")
    annotate_ns(ax, list(centers-offset)+list(centers+offset), dataN+dataY, fontsize=8.5, logy=logy)
    ax.legend([plt.Line2D([0],[0], lw=8, color=colors[0]), plt.Line2D([0],[0], lw=8, color=colors[1])],
              ["DoD=N", "DoD=Y"], frameon=True, loc="best")
    plt.tight_layout(); fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)

def compare_by_type(df, out_png, metric_label, logy=False, dpi=150, no_fliers=False, cmap=DEFAULT_CMAP):
    types = sorted(df["type_label"].unique()); T = len(types)
    fig, ax = plt.subplots(figsize=(min(max(0.9*T, 7), 24), 6), dpi=dpi)
    colors = color_list(cmap, 2); centers = np.arange(1, T+1); offset = 0.12
    dataN, dataY = [], []
    for t in types:
        d = df[df["type_label"]==t]
        dataN.append(d.loc[d["DoD_group"]=="N","value"].dropna().values)
        dataY.append(d.loc[d["DoD_group"]=="Y","value"].dropna().values)
    two_color_boxes(ax, dataN, dataY, centers-offset, centers+offset, 0.18, colors[0], colors[1], no_fliers=no_fliers)
    ax.set_xticks(centers); ax.set_xticklabels(types, rotation=45, ha="right")
    ax.set_xlabel("Gully type"); ax.set_ylabel(metric_label)
    if logy: ax.set_yscale("log"); ax.set_ylabel(f"{metric_label} (log)")
    annotate_ns(ax, list(centers-offset)+list(centers+offset), dataN+dataY, fontsize=8.5, logy=logy)
    ax.legend([plt.Line2D([0],[0], lw=8, color=colors[0]), plt.Line2D([0],[0], lw=8, color=colors[1])],
              ["DoD=N", "DoD=Y"], frameon=True, loc="best")
    plt.tight_layout(); fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)

# ===================== WINSORIZING =====================

def winsorize_by(df, value_col, group_cols, lower_q=None, upper_q=None, debug=False):
    """Winsorize value_col within each group (caps to quantiles)."""
    if lower_q is None and upper_q is None:
        return df
    out = df.copy()
    for key, sub in out.groupby(group_cols, dropna=False):
        vals = sub[value_col]
        lo = vals.quantile(lower_q) if lower_q is not None else None
        hi = vals.quantile(upper_q) if upper_q is not None else None
        if debug:
            print(f"[DEBUG] winsor {group_cols}={key}: lo={lo}, hi={hi}, n={len(sub)}", file=sys.stderr)
        idx = sub.index
        if lo is not None:
            out.loc[idx, value_col] = np.maximum(out.loc[idx, value_col], lo)
        if hi is not None:
            out.loc[idx, value_col] = np.minimum(out.loc[idx, value_col], hi)
    return out

# ===================== STATS =====================

def cliffs_delta_from_ranks(x, y):
    """δ computed from ranks. (Orientation note: see your existing write-up.)"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0: return np.nan
    allv = np.concatenate([x, y])
    ranks = rankdata(allv, method="average")
    rx = ranks[:n1].sum()
    Ux = n1*n2 + n1*(n1+1)/2.0 - rx
    Uy = n1*n2 - Ux
    return float((Ux - Uy) / (n1*n2))

def mwu_p(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0: return np.nan
    return float(mannwhitneyu(x, y, alternative="two-sided", method="auto").pvalue)

def stratified_delta(df, strata_col):
    """Weighted average of within-stratum deltas (weights = n_N * n_Y)."""
    rows = []
    for s, g in df.groupby(strata_col):
        x = g.loc[g["DoD_group"]=="N","value"].to_numpy()
        y = g.loc[g["DoD_group"]=="Y","value"].to_numpy()
        n1, n2 = len(x), len(y)
        if n1 and n2:
            rows.append((n1*n2, cliffs_delta_from_ranks(x, y)))
    if not rows:
        return np.nan
    wsum = sum(w for w,_ in rows)
    return sum(w*d for w,d in rows) / wsum

# ======= ROBUSTNESS HELPERS (permutation, bootstrap+noise, LOO) =======

def _effects_xy(x, y):
    """Core effects on arrays; reuses your δ and MWU (orientation per your function)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    if len(x) == 0 or len(y) == 0:
        return {"delta": np.nan, "Ay": np.nan, "MWU_p": np.nan, "median_diff": np.nan}
    d = cliffs_delta_from_ranks(x, y)
    mwu = mannwhitneyu(x, y, alternative="two-sided", method="auto")
    return {
        "delta": float(d),
        "Ay": 0.5*(d + 1.0),                         # NOTE: you said you'll report 1 - Ay
        "MWU_p": float(mwu.pvalue),
        "median_diff": float(np.nanmedian(y) - np.nanmedian(x))  # Y − N
    }

def perm_test_dod(df, n_perm=2000, stat="delta", strata=("region","type_label"), seed=0):
    """Shuffle DoD labels within strata; two-sided p on |stat|."""
    rng = np.random.default_rng(seed)
    # observed
    x = df.loc[df["DoD_group"]=="N","value"].to_numpy()
    y = df.loc[df["DoD_group"]=="Y","value"].to_numpy()
    obs = _effects_xy(x, y)[stat]
    # cache indices/labels by stratum
    chunks = []
    for _, g in df.groupby(list(strata), dropna=False):
        chunks.append((g.index.to_numpy(), g["DoD_group"].to_numpy()))
    sims = []
    for _ in range(n_perm):
        dfp = df.copy()
        for idx, lab in chunks:
            dfp.loc[idx, "DoD_group"] = rng.permutation(lab)
        xn = dfp.loc[dfp["DoD_group"]=="N","value"].to_numpy()
        yy = dfp.loc[dfp["DoD_group"]=="Y","value"].to_numpy()
        sims.append(_effects_xy(xn, yy)[stat])
    sims = np.asarray(sims, float)
    p_perm = (np.sum(np.abs(sims) >= abs(obs)) + 1.0) / (len(sims) + 1.0)
    return float(obs), float(p_perm)

def bootstrap_noise(df, B=1000, noise_frac=0.10, mode="log", strata=("region","type_label"), seed=42):
    """
    Add plausible measurement error, resample within strata, recompute effects.
    mode='log' ~ multiplicative noise (good for drainage area).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(B):
        d = df.copy()
        v = d["value"].to_numpy(float)
        if mode == "log":
            lv = np.log(v + 1e-12)
            lv = lv + rng.normal(0, noise_frac, size=lv.shape)   # ~N(0, σ), σ≈10% by default
            v = np.exp(lv)
        else:  # absolute noise
            v = v + rng.normal(0, noise_frac*np.nanstd(v), size=v.shape)
        d["value"] = v
        # bootstrap within strata to preserve composition
        parts = []
        for _, g in d.groupby(list(strata), dropna=False):
            if len(g) == 0: 
                continue
            parts.append(g.sample(len(g), replace=True, random_state=rng.integers(1e9)))
        d = pd.concat(parts, axis=0) if parts else d
        x = d.loc[d["DoD_group"]=="N","value"].to_numpy()
        y = d.loc[d["DoD_group"]=="Y","value"].to_numpy()
        eff = _effects_xy(x, y)
        eff["iter"] = b
        rows.append(eff)
    return pd.DataFrame(rows)

def leave_one_out(df, unit="region"):
    """Drop each level of a stratum and recompute effects."""
    out = []
    levels = sorted(map(str, df[unit].dropna().unique()))
    for lv in levels:
        d = df[df[unit] != lv]
        x = d.loc[d["DoD_group"]=="N","value"].to_numpy()
        y = d.loc[d["DoD_group"]=="Y","value"].to_numpy()
        eff = _effects_xy(x, y)
        eff[unit+"_left_out"] = lv
        out.append(eff)
    return pd.DataFrame(out)

# ===================== SUMMARIES / OUTPUTS =====================

def write_summaries(df, pref, value_label):
    # Overall medians
    x = df.loc[df["DoD_group"]=="N","value"].to_numpy()
    y = df.loc[df["DoD_group"]=="Y","value"].to_numpy()
    overall = pd.DataFrame([{
        "n_N": int(np.sum(~np.isnan(x))),
        "n_Y": int(np.sum(~np.isnan(y))),
        "median_N": float(np.nanmedian(x)),
        "median_Y": float(np.nanmedian(y)),
        "MWU_p": mwu_p(x, y),
        "KW_p": float(kruskal(x[~np.isnan(x)], y[~np.isnan(y)])[1]) if (np.sum(~np.isnan(x)) and np.sum(~np.isnan(y))) else np.nan,
        "delta_N_minus_Y": cliffs_delta_from_ranks(x, y),
        # NOTE: per your instruction, leave Ay as-is; you'll report (1 - Ay)
        "Ay_prob_superiority": float(1.0 - 0.5*(cliffs_delta_from_ranks(x, y)+1.0)) if (np.sum(~np.isnan(x)) and np.sum(~np.isnan(y))) else np.nan,
        "metric": value_label,
    }])
    overall.to_csv(f"{pref}_delta_overall.csv", index=False)

    # By REGION
    rows = []
    for r, g in df.groupby("region"):
        xn = g.loc[g["DoD_group"]=="N","value"].to_numpy()
        yy = g.loc[g["DoD_group"]=="Y","value"].to_numpy()
        if len(xn) and len(yy):
            rows.append({
                "region": r,
                "n_N": int(np.sum(~np.isnan(xn))), "n_Y": int(np.sum(~np.isnan(yy))),
                "median_N": float(np.nanmedian(xn)), "median_Y": float(np.nanmedian(yy)),
                "MWU_p": mwu_p(xn, yy),
                "delta_N_minus_Y": cliffs_delta_from_ranks(xn, yy),
                # leave as-is:
                "Ay_prob_superiority": float(1.0 - 0.5*(cliffs_delta_from_ranks(xn, yy)+1.0)),
            })
    if rows:
        by_region = pd.DataFrame(rows).sort_values("region")
        by_region.to_csv(f"{pref}_delta_by_region.csv", index=False)

    # By TYPE
    rows = []
    for t, g in df.groupby("type_label"):
        xn = g.loc[g["DoD_group"]=="N","value"].to_numpy()
        yy = g.loc[g["DoD_group"]=="Y","value"].to_numpy()
        if len(xn) and len(yy):
            rows.append({
                "type": t,
                "n_N": int(np.sum(~np.isnan(xn))), "n_Y": int(np.sum(~np.isnan(yy))),
                "median_N": float(np.nanmedian(xn)), "median_Y": float(np.nanmedian(yy)),
                "MWU_p": mwu_p(xn, yy),
                "delta_N_minus_Y": cliffs_delta_from_ranks(xn, yy),
                # leave as-is:
                "Ay_prob_superiority": float(1.0 - 0.5*(cliffs_delta_from_ranks(xn, yy)+1.0)),
            })
    if rows:
        by_type = pd.DataFrame(rows).sort_values("type")
        by_type.to_csv(f"{pref}_delta_by_type.csv", index=False)

    # Stratified deltas (weighted by n_N*n_Y)
    strat = pd.DataFrame([{
        "stratified_delta_by_region": stratified_delta(df, "region"),
        "stratified_delta_by_type": stratified_delta(df, "type_label"),
        "note": "Weighted by n_N*n_Y within strata; orientation per your δ.",
        "metric": value_label,
    }])
    strat.to_csv(f"{pref}_delta_stratified.csv", index=False)

# ===================== MAIN =====================

def main():
    ap = argparse.ArgumentParser(description="Winsorize by region/type; compute pooled, per-stratum, stratified deltas; and robustness tests.")
    ap.add_argument("--metric", choices=["Drainage_area_fd8","Slope","SPI","TWI"])
    ap.add_argument("--twi", action="store_true"); ap.add_argument("--spi", action="store_true")
    ap.add_argument("--slope", action="store_true"); ap.add_argument("--drainage", action="store_true")
    ap.add_argument("-i", "--in", dest="in_path", help="Path to master CSV. Default: ./master_<METRIC>.csv")
    ap.add_argument("--col", help="Override metric column (default from map).")
    ap.add_argument("--region-col", default=REGION_COL)
    ap.add_argument("--type-col", default=TYPE_COL)

    ap.add_argument("--dod-cols", nargs="+", default=["DoD_2_1","DoD_1_2","DoD"], help="Preferred DoD columns to try")
    ap.add_argument("--p-as-y", action="store_true", default=DEFAULT_P_AS_Y, help="Treat 'P' as 'Y' (default ON).")
    ap.add_argument("--no-p-as-y", dest="p_as_y", action="store_false")

    # Winsor options
    ap.add_argument("--winsor-upper", type=float, help="Upper quantile for winsorizing (e.g., 0.99 caps top 1%).")
    ap.add_argument("--winsor-lower", type=float, help="Lower quantile for winsorizing (e.g., 0.01 caps bottom 1%).")
    ap.add_argument("--winsor-by-region", action="store_true", help="Winsorize within REGION × DoD groups (applied first).")
    ap.add_argument("--winsor-by-type", action="store_true", help="Winsorize within TYPE × DoD groups (applied second).")

    # Legacy global clipping (still supported)
    ap.add_argument("--clip-low", type=float); ap.add_argument("--clip-high", type=float)

    # Robustness toggles
    ap.add_argument("--perm", type=int, default=0, help="Run permutation test with this many shuffles (0=off).")
    ap.add_argument("--perm-strata", default="region,type_label", help="Comma-separated columns for permutation strata.")
    ap.add_argument("--boot", type=int, default=0, help="Run bootstrap-with-noise with this many replicates (0=off).")
    ap.add_argument("--noise-frac", type=float, default=0.10, help="Noise magnitude (10%% default). log mode => multiplicative.")
    ap.add_argument("--noise-mode", choices=["log","absolute"], default="log", help="Noise model for bootstrap.")
    ap.add_argument("--loo-region", action="store_true", help="Run leave-one-region-out analysis.")
    ap.add_argument("--loo-type", action="store_true", help="Run leave-one-type-out analysis.")

    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-fliers", action="store_true")
    ap.add_argument("--logy", action="store_true")
    ap.add_argument("--cmap", default=DEFAULT_CMAP)

    ap.add_argument("--out-prefix", help="Prefix for outputs. Default: dod_<metric>_<col>")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    metric = args.metric or ( "TWI" if args.twi else "SPI" if args.spi else "Slope" if args.slope else "Drainage_area_fd8" if args.drainage else None )
    if not metric:
        raise SystemExit("Select a metric via --metric or one of --twi/--spi/--slope/--drainage.")
    csv_path = Path(args.in_path) if args.in_path else Path(f"master_{metric}.csv")
    value_col_name = args.col or DEFAULT_COL.get(metric)
    if value_col_name is None:
        raise SystemExit(f"No default value column mapped for metric '{metric}'. Use --col to specify.")

    # Load
    try:
        df_full = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise SystemExit(f"Could not open CSV at: {csv_path}")
    value_col = find_col_case(df_full, value_col_name)
    df = load_data(csv_path, args.region_col, args.type_col, value_col, debug=args.debug)

    # DoD grouping
    auto_cols = autodetect_dod_cols(df_full, preferred=args.dod_cols, debug=args.debug)
    per_region_cols, all_needed = build_region_dod_lists(
        df_full=df_full,
        region_series=df["region"].unique(),
        hard_map=HARD_CODED_DOD_MAP,
        default_cols=auto_cols,
        debug=args.debug
    )
    df["DoD_group"] = make_dod_group_per_region(
        df=df.copy(),
        df_full=df_full,
        region_col_display="region",
        per_region_cols=per_region_cols,
        all_needed_cols=all_needed,
        p_as_y=args.p_as_y,
        drop_no_info=True,
        debug=args.debug
    )
    df = df.dropna(subset=["DoD_group"]).copy()

    # Optional legacy clip (overall, before winsorizing)
    if args.clip_low is not None or args.clip_high is not None:
        low  = df["value"].quantile(0.0 if args.clip_low  is None else args.clip_low)
        high = df["value"].quantile(1.0 if args.clip_high is None else args.clip_high)
        df = df[(df["value"] >= low) & (df["value"] <= high)]

    # ---- WINSORIZE passes (if quantiles provided) ----
    if (args.winsor_lower is not None) or (args.winsor_upper is not None):
        if args.winsor_by_region:
            df = winsorize_by(df, value_col="value",
                              group_cols=["region", "DoD_group"],
                              lower_q=args.winsor_lower, upper_q=args.winsor_upper,
                              debug=args.debug)
        if args.winsor_by_type:
            df = winsorize_by(df, value_col="value",
                              group_cols=["type_label", "DoD_group"],
                              lower_q=args.winsor_lower, upper_q=args.winsor_upper,
                              debug=args.debug)

    # ---- Plots (winsorized values) ----
    pref = args.out_prefix or f"dod_{metric}_{value_col}"
    compare_overall(df, f"{pref}_overall.png", value_col, logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers, cmap=args.cmap)
    compare_by_region(df, f"{pref}_by_region.png", value_col, logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers, cmap=args.cmap)
    compare_by_type(df, f"{pref}_by_type.png", value_col, logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers, cmap=args.cmap)
    # Also write SVG
    compare_overall(df, f"{pref}_overall.svg", value_col, logy=args.logy, no_fliers=args.no_fliers, cmap=args.cmap)
    compare_by_region(df, f"{pref}_by_region.svg", value_col, logy=args.logy, no_fliers=args.no_fliers, cmap=args.cmap)
    compare_by_type(df, f"{pref}_by_type.svg", value_col, logy=args.logy, no_fliers=args.no_fliers, cmap=args.cmap)

    # ---- Deltas and summaries (winsorized data) ----
    write_summaries(df, pref, value_col)

    # ---- Robustness tests (optional, only if requested) ----
    # Parse permutation strata
    perm_strata = tuple([s.strip() for s in args.perm_strata.split(",") if s.strip()])

    outputs = [
        f"{pref}_overall.png", f"{pref}_by_region.png", f"{pref}_by_type.png",
        f"{pref}_delta_overall.csv", f"{pref}_delta_by_region.csv", f"{pref}_delta_by_type.csv",
        f"{pref}_delta_stratified.csv", f"{pref}_overall.svg", f"{pref}_by_region.svg", f"{pref}_by_type.svg"
    ]

    if args.perm and args.perm > 0:
        obs_delta, p_perm = perm_test_dod(df, n_perm=args.perm, stat="delta",
                                          strata=perm_strata, seed=123)
        pd.DataFrame([{
            "obs_delta": obs_delta,
            "Ay": 0.5*(obs_delta+1.0),   # NOTE: you'll report 1 - Ay if desired
            "perm_p_two_sided": p_perm,
            "strata": ",".join(perm_strata)
        }]).to_csv(f"{pref}_permtest.csv", index=False)
        outputs.append(f"{pref}_permtest.csv")

    if args.boot and args.boot > 0:
        boot = bootstrap_noise(df, B=args.boot, noise_frac=args.noise_frac,
                               mode=args.noise_mode, strata=perm_strata, seed=123)
        boot.to_csv(f"{pref}_bootstrap_noise.csv", index=False)
        alpha = 0.05
        summ = {
            "delta_mean": float(boot["delta"].mean()),
            "delta_ci_lo": float(np.percentile(boot["delta"], 2.5)),
            "delta_ci_hi": float(np.percentile(boot["delta"],97.5)),
            "median_diff_mean": float(boot["median_diff"].mean()),
            "median_diff_ci_lo": float(np.percentile(boot["median_diff"], 2.5)),
            "median_diff_ci_hi": float(np.percentile(boot["median_diff"],97.5)),
            "prop_sig_MWU": float((boot["MWU_p"] < alpha).mean()),
            "prop_delta_same_sign_as_obs": float(np.mean(np.sign(boot["delta"]) == np.sign(boot["delta"].iloc[0]))),
            "noise_frac": args.noise_frac,
            "noise_mode": args.noise_mode,
            "strata": ",".join(perm_strata)
        }
        pd.DataFrame([summ]).to_csv(f"{pref}_bootstrap_noise_summary.csv", index=False)
        outputs += [f"{pref}_bootstrap_noise.csv", f"{pref}_bootstrap_noise_summary.csv"]

    if args.loo_region:
        loo_reg = leave_one_out(df, unit="region")
        loo_reg.to_csv(f"{pref}_loo_region.csv", index=False)
        outputs.append(f"{pref}_loo_region.csv")

    if args.loo_type:
        loo_type = leave_one_out(df, unit="type_label")
        loo_type.to_csv(f"{pref}_loo_type.csv", index=False)
        outputs.append(f"{pref}_loo_type.csv")

    print("Wrote:", ", ".join(outputs))

if __name__ == "__main__":
    main()
