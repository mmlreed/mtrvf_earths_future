#!/usr/bin/env python3
"""
metric_group_differences_with_stats_robust.py

Analyze values to see differences:
  - across REGIONS
  - across GULLY TYPES

Outputs:
  • Grouped boxplots (region×type, like your original)
  • Kruskal-Wallis per factor (region; type)
  • Pairwise Mann-Whitney U + Cliff’s δ among all region pairs and all type pairs (w/ BH-FDR)
  • Robustness:
      - Permutation test for KW: shuffle REGION within TYPE (for region test), and TYPE within REGION (for type test)
      - Bootstrap with noise (multiplicative by default) within region×type strata
      - Leave-one-out (drop each region; drop each type)

Usage (examples):
  python metric_group_differences_with_stats_robust.py --drainage -i master_Drainage_area_fd8.csv \
      --col max20_2 --winsor-upper 0.99 --winsor-by-region --winsor-by-type \
      --perm 2000 --boot 1000 --noise-frac 0.10 --out-prefix nodod_DA20

  python metric_group_differences_with_stats_robust.py --slope -i master_Slope.csv \
      --col mean20_2 --loo-region --loo-type --out-prefix nodod_Slope
"""

from pathlib import Path
import argparse, sys, re, unicodedata, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kruskal, mannwhitneyu, rankdata

# ---------- Plot defaults ----------
plt.rcParams.update({
    "font.family": "DejaVu Sans",   # or "DejaVu Sans"
    "font.size": 10
})
import matplotlib as mpl
mpl.rcParams["svg.fonttype"] = "none"   # keep text as text in SVG

# ---------- Metric defaults ----------
DEFAULT_COL = {
    "Drainage_area_fd8": "max10_2",   # edit to your preferred epoch/radius
    "Slope":             "med10_2",
    "SPI":               "mean20_2",
    "TWI":               "mean20_2",
}
REGION_COL = "region"
TYPE_COL   = "Gully_Type"
DEFAULT_CMAP = "Set2"

# ---------- Cleaning & type canonicalization (aligned with DoD script) ----------
_ZW  = re.compile(r'[\u200B-\u200D\uFEFF]')
_CTRL= re.compile(r'[\x00-\x1f\x7f]')
EMPTY_TOKENS = {"", "na", "n/a", "none", "null", "nan", "n.a.", ".", "-", "--", " "}
CANON_TYPES = {"Drainage", "Road", "Side", "BO", "Fill", "Toe"}
TYPE_ALIAS_MAP = {
    "drainage":"Drainage","drain":"Drainage","ditch":"Drainage","culvert":"Drainage",
    "road":"Road","rd":"Road","haulroad":"Road",
    "side":"Side","sideslope":"Side","sidehill":"Side",
    "bo":"BO","breakout":"BO","blowout":"BO",
    "fill":"Fill","valleyfill":"Fill","fillface":"Fill",
    "toe":"Toe","toeslope":"Toe",
}

def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = _ZW.sub("", s); s = _CTRL.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def find_col_case(df: pd.DataFrame, desired: str) -> str:
    want = desired.casefold()
    for c in df.columns:
        if str(c).casefold() == want:
            return c
    raise SystemExit(f"Column '{desired}' not found. Columns: {list(df.columns)}")

def _key(s: str) -> str:
    s = clean_text(s).strip("\"'`“”‘’[](){}").casefold()
    return re.sub(r"[^a-z0-9]+", "", s)

def normalize_type_cell(x):
    if pd.isna(x): return np.nan
    raw = str(x); s = clean_text(raw).strip("\"'`“”‘’[](){}")
    if not s: return np.nan
    k = _key(s)
    if k in EMPTY_TOKENS: return np.nan
    if s in CANON_TYPES:  return s
    if k in TYPE_ALIAS_MAP: return TYPE_ALIAS_MAP[k]
    if "drain" in k or "ditch" in k or "culvert" in k: return "Drainage"
    if "road" in k or k == "rd" or "haulroad" in k:   return "Road"
    if "side" in k or "sideslope" in k:               return "Side"
    if k == "bo" or "breakout" in k or "blowout" in k:return "BO"
    if "fill" in k:                                   return "Fill"
    if "toe" in k:                                    return "Toe"
    return np.nan

def load_data(csv_path: Path, region_col: str, type_col: str, value_col: str, debug=False) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rcol = find_col_case(df, region_col)
    tcol = find_col_case(df, type_col)
    vcol = find_col_case(df, value_col)
    df = df.rename(columns={rcol: "region"})
    df["region"] = df["region"].astype(str).apply(clean_text)
    df["value"]  = pd.to_numeric(df[vcol], errors="coerce")
    df["type_norm"]  = df[tcol].apply(normalize_type_cell)
    out = df.dropna(subset=["value", "type_norm"]).copy()
    out["type_label"] = out["type_norm"]
    if debug:
        sys.stderr.write(f"[DEBUG] Regions ({len(out['region'].unique())}): {sorted(out['region'].unique())}\n")
    return out

# ---------- Plotting (grouped region×type) ----------
def color_list(cmap_name, n, reverse=False):
    cmap = plt.get_cmap(cmap_name)
    if reverse and hasattr(cmap, "reversed"): cmap = cmap.reversed()
    xs = np.linspace(0.1, 0.9, n) if n > 1 else np.array([0.5])
    return [cmap(x) for x in xs]

def grouped_boxplot(df, out_png, metric_label, logy=False, dpi=150, no_fliers=False,
                    cmap=DEFAULT_CMAP, figsize=None, edgecolor="black", alpha=0.9,
                    annot_size=9.0, group_width=0.8):
    regions = sorted(df["region"].astype(str).unique()); R = len(regions)
    types   = sorted(df["type_label"].unique());        T = len(types)
    w, h = (figsize if figsize else (min(max(0.9*R, 7), 24), 6))
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)

    colors = {t:c for t,c in zip(types, color_list(cmap, T))}
    gw = max(0.05, min(group_width, 0.95)); bw = gw/max(T, 1)
    centers = np.arange(1, R+1)
    handles = []

    for j, t in enumerate(types):
        pos = centers - gw/2 + (j + 0.5)*bw
        data = [df.loc[(df["region"]==r) & (df["type_label"]==t), "value"].dropna().values for r in regions]
        bp = ax.boxplot(data, positions=pos, widths=bw*0.9, showfliers=not no_fliers, whis=1.5, patch_artist=True)
        for b in bp["boxes"]:   b.set(facecolor=colors[t], edgecolor=edgecolor, alpha=alpha, linewidth=1.1)
        for m in bp["medians"]: m.set(color="black", linewidth=1.2)
        for wline in (bp["whiskers"]+bp["caps"]): wline.set(color=edgecolor, linewidth=1.0)
        handles.append(plt.Line2D([0],[0], color=colors[t], lw=8, alpha=alpha))

        ymin, ymax = ax.get_ylim()
        for x, vals in zip(pos, data):
            if len(vals)==0: continue
            q3 = np.percentile(vals, 75) if len(vals) >= 1 else np.nan
            if np.isnan(q3): continue
            y_text = (q3 * 1.05) if logy and q3 > 0 else (q3 + 0.02*(ymax - ymin))
            ax.text(x, y_text, f"n={len(vals)}", ha="center", va="bottom", fontsize=annot_size)

    ax.set_xticks(centers); ax.set_xticklabels(regions, rotation=45, ha="right")
    ax.set_xlim(0.5, R+0.5); ax.set_xlabel("Region"); ax.set_ylabel(metric_label)
    ax.set_title(f"{metric_label}: by region × Gully_Type")
    if logy: ax.set_yscale("log"); ax.set_ylabel(f"{metric_label} (log)")
    ax.legend(handles, types, title="Gully_Type", loc="best", frameon=True)
    plt.tight_layout(); fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    
def single_factor_boxplot(df, group_col, out_png, metric_label,
                          logy=False, dpi=150, no_fliers=False,
                          cmap=DEFAULT_CMAP, figsize=None,
                          edgecolor="black", alpha=0.9, annot_size=9.0):
    """
    Boxplot of 'value' by a single factor (e.g., 'region' or 'type_label').
    Colors vary by level; n is annotated above each box; honors --logy and --no-fliers.
    """
    levels = sorted(df[group_col].astype(str).unique())
    L = len(levels)
    # width scales with number of groups; clamp to [7, 24] like your grouped plot
    w, h = (figsize if figsize else (min(max(0.9 * L, 7), 24), 6))
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)

    data = [df.loc[df[group_col] == lv, "value"].dropna().values for lv in levels]
    colors = color_list(cmap, L)

    bp = ax.boxplot(
        data,
        positions=np.arange(1, L + 1),
        widths=0.6,
        showfliers=not no_fliers,
        whis=1.5,
        patch_artist=True
    )
    # style
    for i, box in enumerate(bp["boxes"]):
        box.set(facecolor=colors[i], edgecolor=edgecolor, alpha=alpha, linewidth=1.1)
    for med in bp["medians"]:
        med.set(color="black", linewidth=1.2)
    for wline in (bp["whiskers"] + bp["caps"]):
        wline.set(color=edgecolor, linewidth=1.0)

    # annotate n above each box
    ymin, ymax = ax.get_ylim()
    for x, vals in zip(range(1, L + 1), data):
        if len(vals) == 0:
            continue
        try:
            q3 = np.nanpercentile(vals, 75)
        except Exception:
            q3 = ymin + 0.8 * (ymax - ymin)
        y_text = (q3 * 1.05) if (logy and q3 > 0) else (q3 + 0.02 * (ymax - ymin))
        ax.text(x, y_text, f"n={len(vals)}", ha="center", va="bottom", fontsize=annot_size)

    ax.set_xticks(np.arange(1, L + 1))
    ax.set_xticklabels(levels, rotation=45, ha="right")
    ax.set_xlabel(group_col.capitalize())
    ax.set_ylabel(metric_label)
    if logy:
        ax.set_yscale("log")
        ax.set_ylabel(f"{metric_label} (log)")
    ax.set_title(f"{metric_label}: by {group_col}")

    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------- Winsorizing ----------
def winsorize_by(df, value_col, group_cols, lower_q=None, upper_q=None, debug=False):
    if lower_q is None and upper_q is None: return df
    out = df.copy()
    for key, sub in out.groupby(group_cols, dropna=False):
        vals = sub[value_col]
        lo = vals.quantile(lower_q) if lower_q is not None else None
        hi = vals.quantile(upper_q) if upper_q is not None else None
        if debug: print(f"[DEBUG] winsor {group_cols}={key}: lo={lo}, hi={hi}, n={len(sub)}", file=sys.stderr)
        idx = sub.index
        if lo is not None: out.loc[idx, value_col] = np.maximum(out.loc[idx, value_col], lo)
        if hi is not None: out.loc[idx, value_col] = np.minimum(out.loc[idx, value_col], hi)
    return out

# ---------- Stats helpers ----------
def bh_fdr(p):
    p = np.asarray(p, float)
    n = np.sum(~np.isnan(p)); 
    if n == 0: return p
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.minimum.accumulate((p[order] * n) / (np.arange(1, len(p)+1)))
    q = np.full_like(p, np.nan, dtype=float)
    q[order] = np.clip(adj, 0, 1)
    return q

def cliffs_delta_from_ranks(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0: return np.nan
    allv = np.concatenate([a, b])
    ranks = rankdata(allv, method="average")
    ra = ranks[:n1].sum()
    Ua = n1*n2 + n1*(n1+1)/2.0 - ra
    Ub = n1*n2 - Ua
    return float((Ub - Ua) / (n1*n2))  # δ>0 ⇒ group B tends larger

def mwu_p(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a)==0 or len(b)==0: return np.nan
    return float(mannwhitneyu(a, b, alternative="two-sided", method="auto").pvalue)

def kw_over_groups(df, group_col):
    groups = [g["value"].dropna().values for _, g in df.groupby(group_col)]
    labels = [str(k) for k, _ in df.groupby(group_col)]
    # need ≥2 groups with data
    if sum(len(g)>0 for g in groups) < 2:
        return np.nan, np.nan, labels
    H, p = kruskal(*groups, nan_policy="omit")
    return float(H), float(p), labels

def pairwise_mwu_delta(df, group_col, min_n=2):
    rows = []
    # stable order
    levels = sorted([str(k) for k in df[group_col].dropna().unique()])
    for i, gi in enumerate(levels):
        ai = df.loc[df[group_col]==gi, "value"].dropna().values
        for gj in levels[i+1:]:
            bj = df.loc[df[group_col]==gj, "value"].dropna().values
            if len(ai) >= min_n and len(bj) >= min_n:
                p = mwu_p(ai, bj)
                d = cliffs_delta_from_ranks(ai, bj)  # δ>0 ⇒ group_j > group_i
                rows.append({
                    "group1": gi, "group2": gj,
                    "n1": int(len(ai)), "n2": int(len(bj)),
                    "median1": float(np.nanmedian(ai)),
                    "median2": float(np.nanmedian(bj)),
                    "median2_minus_1": float(np.nanmedian(bj) - np.nanmedian(ai)),
                    "MWU_p": float(p),
                    "delta_group2_minus_group1": float(d),
                    "Ay_prob_superiority_group2": float(0.5*(d+1.0)),  # P(group2 > group1)
                })
    out = pd.DataFrame(rows)
    if out.empty: return out
    out["MWU_q_BH"] = bh_fdr(out["MWU_p"].values)
    return out.sort_values(["MWU_p", "group1", "group2"])

# ---------- Robustness (permutation, bootstrap, LOO) ----------
def perm_test_kw(df, group_col, strata_cols, n_perm=2000, seed=123):
    """Permutation p for KW by shuffling group labels within specified strata."""
    rng = np.random.default_rng(seed)
    H_obs, _, _ = kw_over_groups(df, group_col)
    if not np.isfinite(H_obs): 
        return np.nan, np.nan
    chunks = []
    for _, g in df.groupby(list(strata_cols), dropna=False):
        chunks.append((g.index.to_numpy(), g[group_col].astype(str).to_numpy()))
    sims = []
    for _ in range(n_perm):
        d = df.copy()
        for idx, labels in chunks:
            d.loc[idx, group_col] = rng.permutation(labels)
        H, _, _ = kw_over_groups(d, group_col)
        sims.append(H)
    sims = np.asarray(sims, float)
    p = (np.sum(np.abs(sims) >= abs(H_obs)) + 1.0) / (len(sims) + 1.0)
    return float(H_obs), float(p)

def bootstrap_noise_kw(df, group_col, strata_cols, B=1000, noise_frac=0.10, mode="log", seed=123):
    """Noise-injection + bootstrap within strata; KW per replicate."""
    rng = np.random.default_rng(seed)
    rows = []
    v = df["value"].to_numpy(float)
    for b in range(B):
        d = df.copy()
        vv = v.copy()
        if mode == "log":
            lv = np.log(vv + 1e-12)
            lv = lv + rng.normal(0, noise_frac, size=lv.shape)
            vv = np.exp(lv)
        else:
            vv = vv + rng.normal(0, noise_frac*np.nanstd(vv), size=vv.shape)
        d["value"] = vv
        parts = []
        for _, g in d.groupby(list(strata_cols), dropna=False):
            if len(g)==0: continue
            parts.append(g.sample(len(g), replace=True, random_state=rng.integers(1e9)))
        d = pd.concat(parts, axis=0) if parts else d
        H, p, _ = kw_over_groups(d, group_col)
        rows.append({"iter": b, "H": H, "KW_p": p})
    return pd.DataFrame(rows)

def leave_one_out_kw(df, group_col):
    """Drop each level of the group and recompute KW on remaining groups."""
    out = []
    levels = sorted([str(k) for k in df[group_col].dropna().unique()])
    for lv in levels:
        d = df[df[group_col] != lv]
        H, p, _ = kw_over_groups(d, group_col)
        out.append({group_col+"_left_out": lv, "H": H, "KW_p": p})
    return pd.DataFrame(out)

# ---------- CLI / main ----------
def choose_metric(args) -> str:
    if args.metric: return args.metric
    picks = [m for m, flag in {"TWI": args.twi, "SPI": args.spi, "Slope": args.slope, "Drainage_area_fd8": args.drainage}.items() if flag]
    if len(picks) == 1: return picks[0]
    if len(picks) > 1: raise SystemExit("Choose exactly one metric (use --metric or one of --twi/--spi/--slope/--drainage).")
    raise SystemExit("No metric selected.")

def main():
    ap = argparse.ArgumentParser(description="Region/type differences in raw metric values with stats and robustness (no DoD).")
    ap.add_argument("--metric", choices=["Drainage_area_fd8","Slope","SPI","TWI"])
    ap.add_argument("--twi", action="store_true"); ap.add_argument("--spi", action="store_true")
    ap.add_argument("--slope", action="store_true"); ap.add_argument("--drainage", action="store_true")
    ap.add_argument("-i","--in", dest="in_path", help="Path to master CSV. Default: ./master_<METRIC>.csv")
    ap.add_argument("--col", help="Override metric column (default from map).")
    ap.add_argument("--region-col", default=REGION_COL)
    ap.add_argument("--type-col", default=TYPE_COL)

    # plotting
    ap.add_argument("--logy", action="store_true"); ap.add_argument("--no-fliers", action="store_true")
    ap.add_argument("--dpi", type=int, default=150); ap.add_argument("--cmap", default=DEFAULT_CMAP)
    ap.add_argument("--figsize", type=float, nargs=2, metavar=("W","H"))
    ap.add_argument("--group-width", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--edgecolor", default="black")
    ap.add_argument("--annot-size", type=float, default=9.0)

    # winsor / trimming (like your DoD script; applied in order)
    ap.add_argument("--clip-low", type=float); ap.add_argument("--clip-high", type=float)
    ap.add_argument("--winsor-upper", type=float)
    ap.add_argument("--winsor-lower", type=float)
    ap.add_argument("--winsor-by-region", action="store_true")
    ap.add_argument("--winsor-by-type", action="store_true")

    # pairwise settings
    ap.add_argument("--min-n", type=int, default=2, help="Minimum per-group n for pairwise tests.")

    # robustness
    ap.add_argument("--perm", type=int, default=0, help="Permutation shuffles (0=off).")
    ap.add_argument("--boot", type=int, default=0, help="Bootstrap reps (0=off).")
    ap.add_argument("--noise-frac", type=float, default=0.10)
    ap.add_argument("--noise-mode", choices=["log","absolute"], default="log")
    ap.add_argument("--loo-region", action="store_true")
    ap.add_argument("--loo-type", action="store_true")

    ap.add_argument("--out-prefix", help="Prefix for outputs. Default: nodod_<METRIC>_<COL>")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    metric = choose_metric(args)
    csv_path = Path(args.in_path) if args.in_path else Path(f"master_{metric}.csv")
    value_col = args.col or DEFAULT_COL.get(metric)
    if value_col is None:
        raise SystemExit(f"No default column for {metric}. Use --col.")

    try:
        df_full = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise SystemExit(f"Could not open CSV: {csv_path}")
    value_col = find_col_case(df_full, value_col)
    df = load_data(csv_path, args.region_col, args.type_col, value_col, debug=args.debug)

    # optional global clip before winsor
    if args.clip_low is not None or args.clip_high is not None:
        low  = df["value"].quantile(0.0 if args.clip_low  is None else args.clip_low)
        high = df["value"].quantile(1.0 if args.clip_high is None else args.clip_high)
        df = df[(df["value"] >= low) & (df["value"] <= high)]

    # winsor passes
    if (args.winsor_lower is not None) or (args.winsor_upper is not None):
        if args.winsor_by_region:
            df = winsorize_by(df, "value", ["region"], args.winsor_lower, args.winsor_upper, debug=args.debug)
        if args.winsor_by_type:
            df = winsorize_by(df, "value", ["type_label"], args.winsor_lower, args.winsor_upper, debug=args.debug)

    # plotting (PNG + SVG)
    pref = args.out_prefix or f"nodod_{metric}_{value_col}"
    grouped_boxplot(df, f"{pref}_grouped.png", value_col, logy=args.logy, dpi=args.dpi,
                    no_fliers=args.no_fliers, cmap=args.cmap, figsize=args.figsize,
                    edgecolor=args.edgecolor, alpha=args.alpha, annot_size=args.annot_size,
                    group_width=args.group_width)
    grouped_boxplot(df, f"{pref}_grouped.svg", value_col, logy=args.logy, dpi=args.dpi,
                    no_fliers=args.no_fliers, cmap=args.cmap, figsize=args.figsize,
                    edgecolor=args.edgecolor, alpha=args.alpha, annot_size=args.annot_size,
                    group_width=args.group_width)
    # Region-only boxplots (PNG + SVG)
    single_factor_boxplot(df, "region", f"{pref}_by_region.png", value_col,
                      logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers,
                      cmap=args.cmap, figsize=args.figsize,
                      edgecolor=args.edgecolor, alpha=args.alpha,
                      annot_size=args.annot_size)
    single_factor_boxplot(df, "region", f"{pref}_by_region.svg", value_col,
                      logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers,
                      cmap=args.cmap, figsize=args.figsize,
                      edgecolor=args.edgecolor, alpha=args.alpha,
                      annot_size=args.annot_size)

# Type-only boxplots (PNG + SVG)
    single_factor_boxplot(df, "type_label", f"{pref}_by_type.png", value_col,
                      logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers,
                      cmap=args.cmap, figsize=args.figsize,
                      edgecolor=args.edgecolor, alpha=args.alpha,
                      annot_size=args.annot_size)
    single_factor_boxplot(df, "type_label", f"{pref}_by_type.svg", value_col,
                      logy=args.logy, dpi=args.dpi, no_fliers=args.no_fliers,
                      cmap=args.cmap, figsize=args.figsize,
                      edgecolor=args.edgecolor, alpha=args.alpha,
                      annot_size=args.annot_size)
    # ---------- Primary tests ----------
    # Region KW
    H_reg, p_reg, _ = kw_over_groups(df, "region")
    pd.DataFrame([{"KW_H": H_reg, "KW_p": p_reg, "factor": "region", "metric": value_col}]) \
      .to_csv(f"{pref}_kw_region.csv", index=False)
    # Type KW
    H_typ, p_typ, _ = kw_over_groups(df, "type_label")
    pd.DataFrame([{"KW_H": H_typ, "KW_p": p_typ, "factor": "type", "metric": value_col}]) \
      .to_csv(f"{pref}_kw_type.csv", index=False)

    # Pairwise MWU + δ
    pw_reg = pairwise_mwu_delta(df, "region", min_n=args.min_n)
    if not pw_reg.empty:
        pw_reg.to_csv(f"{pref}_pairwise_by_region.csv", index=False)
    pw_typ = pairwise_mwu_delta(df, "type_label", min_n=args.min_n)
    if not pw_typ.empty:
        pw_typ.to_csv(f"{pref}_pairwise_by_type.csv", index=False)

    outputs = [f"{pref}_grouped.png", f"{pref}_grouped.svg",
               f"{pref}_kw_region.csv", f"{pref}_kw_type.csv",
               f"{pref}_pairwise_by_region.csv" if not pw_reg.empty else "",
               f"{pref}_pairwise_by_type.csv" if not pw_typ.empty else ""]

    # ---------- Robustness ----------
    if args.perm and args.perm > 0:
        # For REGION test: shuffle region within TYPE strata (preserve type composition)
        Hobs, pperm = perm_test_kw(df, group_col="region", strata_cols=("type_label",), n_perm=args.perm, seed=123)
        pd.DataFrame([{"KW_H_obs": Hobs, "perm_p_two_sided": pperm,
                       "factor": "region", "strata": "type_label"}]).to_csv(f"{pref}_kw_perm_region.csv", index=False)
        outputs.append(f"{pref}_kw_perm_region.csv")

        # For TYPE test: shuffle type within REGION strata (preserve region composition)
        Hobs, pperm = perm_test_kw(df, group_col="type_label", strata_cols=("region",), n_perm=args.perm, seed=123)
        pd.DataFrame([{"KW_H_obs": Hobs, "perm_p_two_sided": pperm,
                       "factor": "type", "strata": "region"}]).to_csv(f"{pref}_kw_perm_type.csv", index=False)
        outputs.append(f"{pref}_kw_perm_type.csv")

    if args.boot and args.boot > 0:
        boot_reg = bootstrap_noise_kw(df, group_col="region", strata_cols=("region","type_label"),
                                      B=args.boot, noise_frac=args.noise_frac, mode=args.noise_mode, seed=123)
        boot_typ = bootstrap_noise_kw(df, group_col="type_label", strata_cols=("region","type_label"),
                                      B=args.boot, noise_frac=args.noise_frac, mode=args.noise_mode, seed=123)
        boot_reg.to_csv(f"{pref}_kw_boot_region.csv", index=False)
        boot_typ.to_csv(f"{pref}_kw_boot_type.csv", index=False)

        # concise summaries
        def _summ(dfboot, factor):
            return {
                "factor": factor,
                "H_mean": float(dfboot["H"].mean()),
                "H_ci_lo": float(np.percentile(dfboot["H"], 2.5)),
                "H_ci_hi": float(np.percentile(dfboot["H"],97.5)),
                "prop_sig_KW": float((dfboot["KW_p"] < 0.05).mean()),
                "noise_frac": args.noise_frac, "noise_mode": args.noise_mode
            }
        pd.DataFrame([_summ(boot_reg,"region"), _summ(boot_typ,"type")]) \
          .to_csv(f"{pref}_kw_boot_summary.csv", index=False)
        outputs += [f"{pref}_kw_boot_region.csv", f"{pref}_kw_boot_type.csv", f"{pref}_kw_boot_summary.csv"]

    if args.loo_region:
        loo = leave_one_out_kw(df, "region")
        loo.to_csv(f"{pref}_kw_loo_region.csv", index=False)
        outputs.append(f"{pref}_kw_loo_region.csv")
    if args.loo_type:
        loo = leave_one_out_kw(df, "type_label")
        loo.to_csv(f"{pref}_kw_loo_type.csv", index=False)
        outputs.append(f"{pref}_kw_loo_type.csv")

    print("Wrote:", ", ".join([o for o in outputs if o]))

if __name__ == "__main__":
    main()
