#!/usr/bin/env python3
"""
Figures benchmark classic vs bitwise -- version "article scientifique".

All computations use the MEDIAN times, after subtracting init_times.csv:
    t_run = t_total (speedup_fine.csv) - t_init (init_times.csv)

Marker shapes indicate the bitwise algorithm used:
    square = neighbors
    circle = overlaps

Usage:
  python make_plots.py [speedup_fine.csv] [init_times.csv]
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Patch

DEFAULT_CSV, DEFAULT_INIT_CSV = "speedup_fine.csv", "init_times.csv"
INIT_KEYS = ["N", "rho", "alpha", "P", "k_eff"]
STAT = AGG = "median"
SWEEPS_PER_TIMING, TIME_UNIT = 1, ""
COL_W, DBL_W = 3.4, 7.0
WRITE_PNG, OVERWRITE = False, False
MARKERS = ["o", "s", "D", "^", "v", "P", "X"]
PRETTY = {"rho": r"$\rho$", "alpha": r"$\alpha$", "beta": r"$\beta$", "N": r"$N$"}
C_OV, C_NE, BG_OV, BG_NE = "#0072B2", "#B40101", "#d9e8f4", "#f9cfcf"
C_LINE, C_ALT = "#0072B2", "#D55E00"
KINDS = ("indep", "shared")
METHODS = ("bitwise",) + KINDS


# ---------------------------------------------------------------------------
# STYLE
# ---------------------------------------------------------------------------

def latex_ok():
    if shutil.which("latex") is None:
        return False
    try:
        with plt.rc_context({"text.usetex": True}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r"$\alpha$ lp")
            fig.canvas.draw()
            plt.close(fig)
        return True
    except Exception:
        return False


def set_style(use_tex=True):
    use_tex = use_tex and latex_ok()
    if not use_tex:
        print("  (usetex disabled -> mathtext used)", file=sys.stderr)
    plt.rcParams.update({
        "text.usetex": use_tex, "text.latex.preamble": r"\usepackage{amsmath}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.major.size": 3.5, "ytick.minor.size": 2,
        "xtick.major.width": 0.6, "xtick.minor.width": 0.5, "xtick.major.pad": 2.5,
        "xtick.minor.visible": True, "axes.linewidth": 0.6, "axes.labelpad": 2,
        "lines.linewidth": 1.0, "lines.markersize": 3.5, "legend.frameon": False,
        "legend.handlelength": 1.6, "legend.labelspacing": 0.25, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


pretty = lambda name: PRETTY.get(name, name)
tag = lambda **params: "_".join(f"{k}{v:g}" for k, v in params.items())
new_fig = lambda w, h: plt.subplots(figsize=(w, h), layout="constrained")
time_cols = lambda m: (
    f"{'t_bitwise' if m == 'bitwise' else f't_classic_{m}'}_overlaps_{STAT}",
    f"{'t_bitwise' if m == 'bitwise' else f't_classic_{m}'}_neighbors_{STAT}",
)


def fmt_val(v):
    s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def should_skip(path):
    return not OVERWRITE and os.path.exists(path + ".pdf") and (not WRITE_PNG or os.path.exists(path + ".png"))


def save(fig, outdir, name):
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    if WRITE_PNG:
        fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300)
    folder = os.path.join(os.path.basename(os.path.dirname(outdir)), os.path.basename(outdir))
    print(f"  -> {folder}/{name}.pdf" + (" / .png" if WRITE_PNG else ""))
    plt.close(fig)


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------

def select(df, fixed):
    mask = np.ones(len(df), dtype=bool)
    for k, v in fixed.items():
        mask &= np.isclose(df[k].astype(float), v)
    return df[mask]


def snap(df, col, value):
    vals = np.sort(df[col].dropna().unique().astype(float))
    if not len(vals):
        raise ValueError(f"No available values for parameter '{col}' in the current parameter subset.")
    if isinstance(value, str) and value == "max":
        return float(vals[-1])
    v_req = float(value)
    v = float(vals[np.argmin(np.abs(vals - v_req))])
    if not np.isclose(v, v_req):
        print(f"  [info] {col}={v_req:g} not in current subset, using {v:g}", file=sys.stderr)
    return v


def drill(df, specs):
    vals, cur = {}, df
    for col, req in specs:
        v = snap(cur, col, req)
        vals[col], cur = v, select(cur, {col: v})
    return vals, cur


def param_groups(df, col, values):
    avail = sorted(df[col].dropna().unique()) if values is None else sorted({snap(df, col, v) for v in values})
    return [(rf"${col}={v:g}$", select(df, {col: v})) for v in avail]

def make_pivot(sub, x, y, zcol):
    return sub.pivot_table(index=y, columns=x, values=zcol, aggfunc=AGG).sort_index().sort_index(axis=1)


def subtract_init_times(df_run, df_init, tcols):
    req = INIT_KEYS + tcols
    for label, frame in (("run", df_run), ("init", df_init)):
        missing = [c for c in req if c not in frame.columns]
        if missing:
            sys.exit(f"Missing columns in {label} file: {missing}")

    run_w, init_w = df_run.copy(), df_init[req].copy()
    for frame in (run_w, init_w):
        frame["_rho_key"] = frame["rho"].astype(float).round(9)
        frame["_alpha_key"] = frame["alpha"].astype(float).round(9)
    keys = ["_rho_key" if k == "rho" else "_alpha_key" if k == "alpha" else k for k in INIT_KEYS]

    if init_w.duplicated(subset=keys).any():
        sys.exit(f"Found {int(init_w.duplicated(subset=keys).sum())} duplicate rows in init file on {INIT_KEYS}")

    merged = run_w.merge(init_w[keys + tcols], on=keys, how="left", validate="many_to_one", suffixes=("", "_init"))
    n_missing = int(merged[f"{tcols[0]}_init"].isna().sum())
    if n_missing:
        print(f"  [warn] {n_missing}/{len(merged)} rows without exact init match -> NaN", file=sys.stderr)

    for col in tcols:
        diff = merged[col] - merged[f"{col}_init"]
        if (n_neg := int((diff < 0).sum())):
            print(f"  [warn] {col}: {n_neg} negative (total - init) values excluded (min={diff.min():.4g})", file=sys.stderr)
        merged[col] = diff.where(diff >= 0.0)
    return merged.drop(columns=[f"{c}_init" for c in tcols] + ["_rho_key", "_alpha_key"])


def add_bitwise_choice(df):
    """Select the bitwise implementation with the shortest measured runtime."""
    t_ov = df[time_cols("bitwise")[0]].to_numpy(dtype=float)
    t_ne = df[time_cols("bitwise")[1]].to_numpy(dtype=float)
    ov_ok, ne_ok = np.isfinite(t_ov), np.isfinite(t_ne)
    df["bitwise_neighbors_used"] = ne_ok & (~ov_ok | (t_ne <= t_ov))
    return df


def method_legend_handles():
    return [
        Line2D([], [], ls="", marker="s", ms=5, mfc="none", mec="black", label="Bitwise: neighbors"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="none", mec="black", label="Bitwise: overlaps"),
    ]


# ---------------------------------------------------------------------------
# PLOTS
# ---------------------------------------------------------------------------

def cell_boundary(ax, cls, **kw):
    ny, nx = cls.shape
    kw.setdefault("solid_capstyle", "butt")
    drawn = False
    for i in range(ny):
        for j in range(nx - 1):
            if np.isfinite(cls[i, j]) and np.isfinite(cls[i, j + 1]) and cls[i, j] != cls[i, j + 1]:
                ax.plot([j + 0.5] * 2, [i - 0.5, i + 0.5], **kw)
                drawn = True
    for i in range(ny - 1):
        for j in range(nx):
            if np.isfinite(cls[i, j]) and np.isfinite(cls[i + 1, j]) and cls[i, j] != cls[i + 1, j]:
                ax.plot([j - 0.5, j + 0.5], [i + 0.5] * 2, **kw)
                drawn = True
    return drawn


def thin_labels(values, max_labels):
    n = len(values)
    step = int(np.ceil(n / max_labels)) if n > max_labels else 1
    return [f"{v:g}" if (n - 1 - i) % step == 0 else "" for i, v in enumerate(values)]


def grid_axes(ax, X, Y, x, y, max_x=9, max_y=10):
    ax.set_xlim(-0.5, len(X) - 0.5)
    ax.set_ylim(-0.5, len(Y) - 0.5)
    ax.set_xticks(np.arange(len(X)))
    ax.set_xticklabels(thin_labels(X, max_x))
    ax.set_yticks(np.arange(len(Y)))
    ax.set_yticklabels(thin_labels(Y, max_y))
    ax.tick_params(axis="both", which="both", length=0)
    ax.minorticks_off()
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(pretty(y))


def symbol_map(df, x, y, method, name, outdir):
    c_ov, c_ne = time_cols(method)
    p_ov, p_ne = make_pivot(df, x, y, c_ov), make_pivot(df, x, y, c_ne)
    p_bits = make_pivot(df, x, y, "bitwise_neighbors_used")

    idx, col = p_ov.index.union(p_ne.index), p_ov.columns.union(p_ne.columns)
    T_ov, T_ne = p_ov.reindex(index=idx, columns=col).values, p_ne.reindex(index=idx, columns=col).values
    B = p_bits.reindex(index=idx, columns=col).values
    ny, nx = T_ov.shape
    if ny < 2 or nx < 2:
        print(f"  [skip] {name}: not enough points for a 2D grid")
        return

    ov_ok, ne_ok = np.isfinite(T_ov), np.isfinite(T_ne)
    ov_wins = ov_ok & (~ne_ok | (T_ov <= T_ne))
    ne_wins = ne_ok & ~ov_wins
    bit_ne_wins = np.isfinite(B) & (B >= 0.5)
    bit_ov_wins = np.isfinite(B) & (B < 0.5)

    W, LEG_H = COL_W, 0.55
    H = float(np.clip(0.13 * ny + 1.0, 2.0, 3.6)) + LEG_H
    fig, (ax, ax_leg) = plt.subplots(2, 1, figsize=(W, H), layout="constrained", gridspec_kw={"height_ratios": [H - LEG_H, LEG_H]})
    ax_leg.axis("off")

    cls = np.full(T_ov.shape, np.nan)
    cls[ov_wins], cls[ne_wins] = 0, 1
    ax.pcolormesh(
        np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5, np.ma.masked_invalid(cls),
        cmap=ListedColormap([BG_OV, BG_NE]), vmin=0, vmax=1, edgecolors="white", linewidth=0.8, zorder=1,
    )

    cell = min((W - 0.65) * 72 / nx, (H - 1.0) * 72 / ny)
    size_ov, size_ne = float(np.clip((0.55 * cell) ** 2, 4, 45)), float(np.clip((0.45 * cell) ** 2, 3, 38))

    for winner_mask, color in ((ov_wins, C_OV), (ne_wins, C_NE)):
        for bit_mask, marker, size in ((bit_ne_wins, "s", size_ne), (bit_ov_wins, "o", size_ov)):
            mask = winner_mask & bit_mask
            ii, jj = np.where(mask)
            if len(ii):
                ax.scatter(jj, ii, marker=marker, s=size, color=color, linewidths=0, zorder=3)

    cell_boundary(ax, cls, color="0.15", lw=1.0, zorder=4)
    grid_axes(ax, col.values.astype(float), idx.values.astype(float), x, y)

    handles = [
        Patch(facecolor=BG_NE, edgecolor="none", label="Classic: neighbors"),
        Patch(facecolor=BG_OV, edgecolor="none", label="Classic: overlaps"),
        *method_legend_handles(),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=2, frameon=False, handlelength=1.6, handleheight=1.2, columnspacing=2.0, borderaxespad=0)
    save(fig, outdir, name)


def heatmap(df, x, y, zcol, name, label, outdir):
    piv = make_pivot(df, x, y, zcol)
    p_bits = make_pivot(df, x, y, "bitwise_neighbors_used")
    Z = piv.values
    B = p_bits.reindex(index=piv.index, columns=piv.columns).values
    vals = Z[np.isfinite(Z)]
    if vals.size == 0 or piv.shape[0] < 2 or piv.shape[1] < 2:
        print(f"  [skip] {name}: not enough points for a 2D grid")
        return

    vmin, vmax = float(vals.min()), float(vals.max())
    if vmin == vmax:
        d = max(abs(vmin) * 1e-9, 1e-12)
        vmin, vmax = vmin - d, vmax + d

    ny, nx = Z.shape
    fig, ax = new_fig(COL_W, float(np.clip(0.13 * ny + 1.0, 2.0, 3.4)))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin, vmax)

    valid = np.isfinite(Z) & np.isfinite(B)
    for mask, marker in ((valid & (B >= 0.5), "s"), (valid & (B < 0.5), "o")):
        ii, jj = np.where(mask)
        if len(ii):
            ax.scatter(jj, ii, marker=marker, s=35, c=Z[ii, jj], cmap=cmap, norm=norm, edgecolors=(0, 0, 0, 0.45), linewidths=0.25, zorder=4)

    mesh = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mesh.set_array([])

    grid_axes(ax, piv.columns.values.astype(float), piv.index.values.astype(float), x, y)

    handles = method_legend_handles()
    if vmin < 1 <= vmax:
        above = np.where(np.isfinite(Z), Z >= 1, np.nan)
        if cell_boundary(ax, above, color="black", lw=1.4, zorder=5):
            handles.insert(0, Line2D([], [], color="black", lw=1.4, label="speed-up $=1$"))
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.9, edgecolor="0.7", fancybox=False, borderpad=0.3)

    cb = fig.colorbar(mesh, ax=ax, shrink=0.95, pad=0.02, aspect=25)
    cb.outline.set_linewidth(0.6)
    ticks = np.linspace(vmin, vmax, 5)
    cb.set_ticks(ticks)
    cb.set_ticklabels([fmt_val(t) for t in ticks])
    cb.minorticks_off()
    cb.ax.tick_params(direction="out", length=3, width=0.6, right=True)
    cb.set_label(label)
    save(fig, outdir, name)

def line_curves(groups, x, zcol, name, ylabel, outdir, cmap_name=None):
    groups = [(lab, sub) for lab, sub in groups if sub[x].nunique() >= 2]
    if not groups:
        print(f"  [skip] {name}: not enough {x} values")
        return

    n = len(groups)
    palette = [C_LINE] * n if (cmap_name is None or n == 1) else plt.get_cmap(cmap_name)(np.linspace(0.05, 0.85, n))
    fig, ax = new_fig(COL_W, 0.78 * COL_W)

    for i, (lab, s) in enumerate(groups):
        c = s.groupby(x)[zcol].agg(AGG).sort_index()
        bitwise_choice = s.groupby(x)["bitwise_neighbors_used"].mean().reindex(c.index)
        color = palette[i]

        ax.plot(c.index, c.values, color=color, label=lab or None)

        for use_neighbors, marker in ((True, "s"), (False, "o")):
            mask = (bitwise_choice >= 0.5) if use_neighbors else (bitwise_choice < 0.5)
            mask &= np.isfinite(c.values) & np.isfinite(bitwise_choice.values)
            if mask.any():
                ax.scatter(c.index.values[mask], c.values[mask], marker=marker, s=22, facecolors="none", edgecolors=[color], linewidths=0.9, zorder=3)

    lo, hi = ax.get_ylim()
    if lo < 1 < hi:
        ax.axhline(1.0, color="k", lw=0.5, ls=":", zorder=0)

    if x == "beta":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(ylabel)

    if n > 1:
        group_legend = ax.legend(loc="best", ncol=2 if n > 6 else 1)
        ax.add_artist(group_legend)

    ax.legend(handles=method_legend_handles(), loc="upper right", frameon=True, framealpha=0.9, edgecolor="0.7", fancybox=False, borderpad=0.3)
    save(fig, outdir, name)


def nonneighbor_plot(df, method, N, alpha, beta, name, outdir):
    c = df.groupby("rho")[time_cols(method)[0]].agg(AGG).dropna()
    x = (1.0 - c.index.values.astype(float)) * N
    order = np.argsort(x)
    x, t = x[order], c.values[order] / SWEEPS_PER_TIMING
    fit = x > 1e-9
    if fit.sum() < 3:
        print(f"  [skip] {name}: not enough rho values")
        return

    b, a = np.polyfit(x[fit], t[fit], 1)
    ss_res, ss_tot = np.sum((t[fit] - a - b * x[fit]) ** 2), np.sum((t[fit] - t[fit].mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    P = alpha * N

    fig, ax = new_fig(COL_W, 0.78 * COL_W)
    xx = np.linspace(0, x.max(), 200)
    ax.plot(xx, a + b * xx, color="0.3", lw=0.8, label=rf"linear fit, $R^2={r2:.3f}$")
    ax.plot(x[fit], t[fit], ls="", marker="o", ms=3.5, color=C_LINE, label="overlaps + non-neighbors")
    if (~fit).any():
        ax.plot(x[~fit], t[~fit], ls="", marker="^", ms=4.5, color=C_ALT, label="pure overlaps")
    ax.axvline(P, color="0.4", lw=0.7, ls="--", label=r"$(1-\rho)N = P$")
    ax.set_xlim(left=-0.02 * x.max())
    ax.set_ylim(bottom=0)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.set_xlabel(r"$(1-\rho)N$")
    lab = "Bitwise" if method == "bitwise" else f"Classic {method}"
    unit = f" ({TIME_UNIT})" if TIME_UNIT else ""
    ax.set_ylabel(f"{lab} time per sweep{unit}")
    ax.legend(loc="upper left")
    save(fig, outdir, name)

    if a > 0:
        print(f"  [fit {method}] t = a + b x : a = {a:.4g}, b = {b:.4g}, t(x=P)/a = {1 + b * P / a:.2f}, R2 = {r2:.3f}")
    else:
        print(f"  [fit {method}] ordonnée à l'origine négative ou nulle : a = {a:.4g}")


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    parser.add_argument("init_csv", nargs="?", default=None)
    parser.add_argument("--png", action="store_true", help="also save PNGs")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing figures")
    parser.add_argument("--no-tex", action="store_true", help="disable LaTeX rendering")
    parser.add_argument("-h", "--help", action="help", help="show this help message")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    global WRITE_PNG, OVERWRITE
    args = parse_args()
    WRITE_PNG = WRITE_PNG or args.png
    OVERWRITE = OVERWRITE or args.overwrite

    csv = args.csv + ".csv" if not os.path.exists(args.csv) and os.path.exists(args.csv + ".csv") else args.csv
    if not os.path.exists(csv):
        sys.exit(f"File not found: {csv}")
    init_csv = args.init_csv or os.path.join(os.path.dirname(os.path.abspath(csv)), DEFAULT_INIT_CSV)
    if not os.path.exists(init_csv):
        sys.exit(f"Init file not found: {init_csv}")

    # Parameters
    N_1, BETAS_1, RHO_MIN_1, RHO_MAX_1 = "max", None, 0.5, 1.0
    N_2, RHO_2, ALPHA_2 = "max", 1.0, 0.1
    N_3, RHO_3, ALPHAS_3 = "max", 0.5, [0.05, 0.1, 0.2, 0.4, 0.8]
    N_4, BETA_4 = "max", 1.0
    ALPHA_5, BETA_5 = 0.1, 1.0
    N_6, BETA_6, ALPHAS_6 = "max", 1.0, [0.05, 0.1, 0.2, 0.4, 0.8]
    N_7, ALPHA_7, BETA_7 = "max", 0.05, 1.0
    RHO_8, ALPHA_8, NS_8 = 0.5, 0.1, None

    set_style(not args.no_tex)
    df_total, df_init = pd.read_csv(csv), pd.read_csv(init_csv)

    root = os.path.join(os.path.dirname(os.path.abspath(csv)), "figures")
    outdirs = {k: os.path.join(root, k) for k in METHODS}
    best_dirs = {m: os.path.join(root, "best_method", s) for m, s in (("bitwise", "bits"), ("indep", "indep"), ("shared", "shared"))}
    for d in (*outdirs.values(), *best_dirs.values()):
        os.makedirs(d, exist_ok=True)

    tcols = [c for m in METHODS for c in time_cols(m)]
    missing = [c for c in dict.fromkeys(INIT_KEYS + ["beta"] + tcols) if c not in df_total.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}\nAvailable: {list(df_total.columns)}")

    df = subtract_init_times(df_total, df_init, tcols)
    df = add_bitwise_choice(df)

    t_bits = np.fmin(df[time_cols("bitwise")[0]], df[time_cols("bitwise")[1]])
    for k in KINDS:
        t_cl = np.fmin(df[time_cols(k)[0]], df[time_cols(k)[1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            sp = t_cl / t_bits
            sp[~np.isfinite(sp) | (t_bits <= 0) | (t_cl <= 0)] = np.nan
        df[f"speedup_{k}"] = sp

    print("Available values:", file=sys.stderr)
    for k in ("N", "rho", "alpha", "beta"):
        print(f"  {k}: {sorted(df[k].dropna().unique())}", file=sys.stderr)
    speed_lab = {k: rf"Speed-up vs classic {k}" for k in KINDS}
    print("Figures:")

    # 1. Best algorithm grids
    v1, sub_N = drill(df, [("N", N_1)])
    betas = sorted(sub_N["beta"].dropna().unique()) if BETAS_1 is None else sorted({snap(sub_N, "beta", v) for v in BETAS_1})
    for beta in betas:
        sub = select(sub_N, {"beta": beta})
        sub = sub[sub["rho"].between(RHO_MIN_1 - 1e-9, RHO_MAX_1 + 1e-9)]
        for m in METHODS:
            name = f"best_algo_{m}_alpha_rho_{tag(N=v1['N'], beta=beta)}"
            if not should_skip(os.path.join(best_dirs[m], name)):
                symbol_map(sub, "rho", "alpha", m, name, best_dirs[m])

    # 2–8. Speed-up & timing plots
    specs = [
        ("line", [("N", N_2), ("rho", RHO_2), ("alpha", ALPHA_2)], "beta", "speedup_vs_beta_{k}_{tag}", KINDS, None),
        ("line_grp", [("N", N_3), ("rho", RHO_3)], ("alpha", ALPHAS_3, "beta"), "speedup_vs_beta_alphas_{k}_{tag}", KINDS, "viridis"),
        ("heat", [("N", N_4), ("beta", BETA_4)], ("rho", "alpha"), "speedup_{k}_alpha_rho_{tag}", KINDS, None),
        ("heat", [("alpha", ALPHA_5), ("beta", BETA_5)], ("rho", "N"), "speedup_{k}_N_rho_{tag}", KINDS, None),
        ("line_grp", [("N", N_6), ("beta", BETA_6)], ("alpha", ALPHAS_6, "rho"), "speedup_vs_rho_alphas_{k}_{tag}", KINDS, "viridis"),
        ("nonneg", [("N", N_7), ("alpha", ALPHA_7), ("beta", BETA_7)], None, "time_{m}_vs_nonneighbors_{tag}", METHODS, None),
        ("line_grp", [("rho", RHO_8), ("alpha", ALPHA_8)], ("N", NS_8, "beta"), "speedup_vs_beta_N_{k}_{tag}", KINDS, "viridis"),
    ]

    for kind, fixed_specs, axis_spec, tmpl, targets, cmap in specs:
        vals, sub = drill(df, fixed_specs)
        t_str = tag(**vals)

        if kind == "line":
            for k in targets:
                line_curves([("", sub)], axis_spec, f"speedup_{k}", tmpl.format(k=k, tag=t_str), speed_lab[k], outdirs[k])
        elif kind == "line_grp":
            gcol, gvals, xcol = axis_spec
            groups = param_groups(sub, gcol, gvals)
            for k in targets:
                line_curves(groups, xcol, f"speedup_{k}", tmpl.format(k=k, tag=t_str), speed_lab[k], outdirs[k], cmap)
        elif kind == "heat":
            xcol, ycol = axis_spec
            for k in targets:
                heatmap(sub, xcol, ycol, f"speedup_{k}", tmpl.format(k=k, tag=t_str), speed_lab[k], outdirs[k])
        elif kind == "nonneg":
            for m in targets:
                nonneighbor_plot(sub, m, vals["N"], vals["alpha"], vals["beta"], tmpl.format(m=m, tag=t_str), outdirs[m])


if __name__ == "__main__":
    main()