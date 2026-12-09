#!/usr/bin/env python3
"""
Figures benchmark classic vs bitwise.
All computations use the MEDIAN times.

  1. 3 symbol grids (alpha vs rho): fastest algorithm (overlaps = circle,
     neighbors = square) for bitwise / classic indep / classic shared.
  2. 2 curves speed-up vs beta (indep, shared): N, rho, alpha fixed.
  3. 2 curves speed-up vs beta (indep, shared): N, rho fixed, several alpha.
  4. 2 colour maps speed-up (indep, shared): alpha vs rho, N and beta fixed.
  5. 2 colour maps speed-up (indep, shared): N vs rho, alpha and beta fixed.

Speed-up = min(t_classic_overlaps, t_classic_neighbors)
         / min(t_bitwise_overlaps, t_bitwise_neighbors)
(NaN ignored: if only one algorithm was measured, it is the best.)

Usage:
  python make_plots.py [speedup_fine.csv]
"""

import os
import shutil
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

DEFAULT_CSV = "speedup_fine.csv"
STAT = "median"
AGG = "median"

MARKERS = ["o", "s", "D", "^", "v", "P", "X"]
PRETTY = {
    "rho": r"$\rho$",
    "alpha": r"$\alpha$",
    "beta": r"$\beta$",
    "N": r"$N$",
}
C_OV, C_NE = "C0", "#ff7f0e"
KINDS = ("indep", "shared")


# --------------------------------------------------------------------------- style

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
        "text.usetex": use_tex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.formatter.use_mathtext": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 2.0,
        "legend.labelspacing": 0.3,
        "legend.handletextpad": 0.5,
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.2,
        "savefig.dpi": 300,
    })


def pretty(name):
    return PRETTY.get(name, name)


def fmt_val(v):
    s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def save(fig, outdir, name):
    kw = dict(bbox_inches="tight", pad_inches=0.05)
    fig.savefig(os.path.join(outdir, f"{name}.pdf"), **kw)
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300, **kw)
    print(f"  -> {name}.pdf / .png")
    plt.close(fig)


# --------------------------------------------------------------------------- data

def select(df, fixed):
    mask = np.ones(len(df), dtype=bool)
    for k, v in fixed.items():
        mask &= np.isclose(df[k].astype(float), v)
    return df[mask]


def snap(df, col, value):
    """Nearest value available in df[col]. value='max' -> maximum."""
    vals = np.sort(df[col].dropna().unique().astype(float))
    if isinstance(value, str) and value == "max":
        return float(vals[-1])
    v = float(vals[np.argmin(np.abs(vals - value))])
    if not np.isclose(v, value):
        print(f"  [info] {col}={value:g} not in file, using {v:g}", file=sys.stderr)
    return v


def make_pivot(sub, x, y, zcol):
    piv = sub.pivot_table(index=y, columns=x, values=zcol, aggfunc=AGG)
    return piv.sort_index().sort_index(axis=1)


def time_cols(method):
    """(overlaps column, neighbors column) of the median times of a method."""
    if method == "bitwise":
        base = "t_bitwise"
    else:
        base = f"t_classic_{method}"
    return f"{base}_overlaps_{STAT}", f"{base}_neighbors_{STAT}"


# --------------------------------------------------------------------------- plots

def cell_boundary(ax, cls, **kw):
    ny, nx = cls.shape
    kw.setdefault("solid_capstyle", "butt")
    drawn = False
    for i in range(ny):
        for j in range(nx - 1):
            if np.isfinite(cls[i, j]) and np.isfinite(cls[i, j + 1]) \
                    and cls[i, j] != cls[i, j + 1]:
                ax.plot([j + 0.5] * 2, [i - 0.5, i + 0.5], **kw)
                drawn = True
    for i in range(ny - 1):
        for j in range(nx):
            if np.isfinite(cls[i, j]) and np.isfinite(cls[i + 1, j]) \
                    and cls[i, j] != cls[i + 1, j]:
                ax.plot([j - 0.5, j + 0.5], [i + 0.5] * 2, **kw)
                drawn = True
    return drawn


def grid_axes(ax, X, Y, x, y, title):
    nx, ny = len(X), len(Y)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xticks(np.arange(nx))
    ax.set_xticklabels([f"{v:g}" for v in X], rotation=45 if nx > 8 else 0)
    ax.set_yticks(np.arange(ny))
    ax.set_yticklabels([f"{v:g}" for v in Y])
    ax.tick_params(axis="both", which="both", length=0)
    ax.minorticks_off()
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(pretty(y))
    ax.set_title(title, fontsize=10)


def symbol_map(df, x, y, method, name, title, outdir):
    """
    Symbol grid: fastest algorithm (comparison of the median times).
    circle = overlaps, square = neighbors.
    """
    c_ov, c_ne = time_cols(method)
    p_ov = make_pivot(df, x, y, c_ov)
    p_ne = make_pivot(df, x, y, c_ne)
    idx = p_ov.index.union(p_ne.index)
    col = p_ov.columns.union(p_ne.columns)
    T_ov = p_ov.reindex(index=idx, columns=col).values
    T_ne = p_ne.reindex(index=idx, columns=col).values

    ny, nx = T_ov.shape
    if ny < 2 or nx < 2:
        print(f"  [skip] {name}: not enough points for a 2D grid")
        return

    ov_ok, ne_ok = np.isfinite(T_ov), np.isfinite(T_ne)
    # if only one algorithm was measured, it is the best
    ov_wins = ov_ok & (~ne_ok | (T_ov <= T_ne))
    ne_wins = ne_ok & ~ov_wins

    fig, ax = plt.subplots(
        figsize=(np.clip(0.35 * nx + 3.0, 4.6, 8),
                 np.clip(0.25 * ny + 2.2, 3.4, 6) + 0.4)
    )
    for mask, m, c in ((ov_wins, "o", C_OV), (ne_wins, "s", C_NE)):
        ii, jj = np.where(mask)
        ax.scatter(jj, ii, marker=m, s=45, color=c, zorder=3)

    grid_axes(ax, col.values.astype(float), idx.values.astype(float), x, y, title)
    ax.set_xticks(np.arange(nx + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(ny + 1) - 0.5, minor=True)
    ax.grid(True, which="minor", color="0.85", linewidth=0.5, zorder=0)

    ax.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=7, color=C_OV, label="overlaps"),
            Line2D([], [], ls="", marker="s", ms=7, color=C_NE, label="neighbors"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
        framealpha=0.9, edgecolor="0.7",
    )
    fig.tight_layout()
    save(fig, outdir, name)


def heatmap(df, x, y, zcol, name, label, title, outdir):
    """Colour map of zcol (median over the remaining parameters)."""
    piv = make_pivot(df, x, y, zcol)
    Z = piv.values
    vals = Z[np.isfinite(Z)]
    if vals.size == 0 or piv.shape[0] < 2 or piv.shape[1] < 2:
        print(f"  [skip] {name}: not enough points for a 2D grid")
        return

    vmin, vmax = float(vals.min()), float(vals.max())
    if vmin == vmax:
        d = max(abs(vmin) * 1e-9, 1e-12)
        vmin, vmax = vmin - d, vmax + d

    ny, nx = Z.shape
    X, Y = piv.columns.values.astype(float), piv.index.values.astype(float)

    fig, ax = plt.subplots(
        figsize=(np.clip(0.35 * nx + 3.0, 4.6, 8),
                 np.clip(0.25 * ny + 2.2, 3.4, 6))
    )
    mesh = ax.pcolormesh(
        np.arange(nx), np.arange(ny), np.ma.masked_invalid(Z),
        shading="nearest", cmap="viridis", norm=Normalize(vmin, vmax),
        edgecolors="face", linewidth=0.5,
    )
    grid_axes(ax, X, Y, x, y, title)

    # boundary speed-up = 1 when the map straddles 1
    if vmin < 1 < vmax:
        above = np.where(np.isfinite(Z), Z >= 1, np.nan)
        if cell_boundary(ax, above, color="black", lw=2.0, zorder=5):
            ax.legend(handles=[Line2D([], [], color="black", lw=2.0,
                                      label="speed-up $=1$")],
                      loc="upper right", framealpha=0.9, edgecolor="0.7")

    cb = fig.colorbar(mesh, ax=ax, shrink=0.92, pad=0.03, aspect=25)
    cb.outline.set_linewidth(0.8)
    ticks = np.linspace(vmin, vmax, 5)
    cb.set_ticks(ticks)
    cb.set_ticklabels([fmt_val(t) for t in ticks])
    cb.minorticks_off()
    cb.ax.tick_params(direction="out", length=4, width=0.8, right=True, labelsize=9)
    cb.set_label(label)

    fig.tight_layout()
    save(fig, outdir, name)


def beta_curves(groups, zcol, name, ylabel, title, outdir, cmap_name=None):
    """
    Curves zcol vs beta. groups = list of (label, sub-dataframe).
    A single group -> single curve.
    """
    groups = [(l, s) for l, s in groups if s["beta"].nunique() >= 2]
    if not groups:
        print(f"  [skip] {name}: not enough beta values")
        return

    n = len(groups)
    if cmap_name is None or n == 1:
        palette = ["C0"] * n
    else:
        palette = plt.get_cmap(cmap_name)(np.linspace(0.1, 0.85, n))

    fig, ax = plt.subplots(figsize=(4, 3.2))
    for i, (lab, s) in enumerate(groups):
        c = s.groupby("beta")[zcol].agg(AGG).sort_index()
        ax.plot(c.index, c.values, marker=MARKERS[i % len(MARKERS)],
                markersize=4, color=palette[i], label=lab)

    lo, hi = ax.get_ylim()
    if lo < 1 < hi:
        ax.axhline(1.0, color="k", lw=0.6, ls=":", zorder=0)

    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.set_xlabel(pretty("beta"))
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    if n > 1:
        ax.legend(framealpha=0.9, edgecolor="0.7", ncol=2 if n > 6 else 1)

    fig.tight_layout()
    save(fig, outdir, name)


# --------------------------------------------------------------------------- main

def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    if not os.path.exists(csv) and os.path.exists(csv + ".csv"):
        csv += ".csv"
    if not os.path.exists(csv):
        sys.exit(f"File not found: {csv}")

    # =======================================================================
    # PARAMÈTRES -- à choisir à la main, graphe par graphe.
    # N = "max" -> plus grand N présent dans le fichier.
    # Chaque valeur est ramenée à la valeur la plus proche du fichier.
    # =======================================================================

    # Plot 1 : grilles de symboles (alpha vs rho) -- N et beta fixés
    N_1, BETA_1 = "max", 1.0

    # Plot 2 : speed-up vs beta -- N, rho, alpha fixés
    N_2, RHO_2, ALPHA_2 = "max", 1.0, 0.1

    # Plot 3 : speed-up vs beta, plusieurs alpha -- N, rho fixés
    N_3, RHO_3 = "max", 1.0
    ALPHAS_3 = None          # liste, ex. [0.05, 0.1, 0.2] ; None = tous

    # Plot 4 : color plot speed-up (alpha vs rho) -- N et beta fixés
    N_4, BETA_4 = "max", 1.0

    # Plot 5 : color plot speed-up (N vs rho) -- alpha et beta fixés
    ALPHA_5, BETA_5 = 0.1, 1.0

    # =======================================================================

    set_style(True)
    df = pd.read_csv(csv)
    outdir = os.path.join(os.path.dirname(os.path.abspath(csv)), "figures")
    os.makedirs(outdir, exist_ok=True)

    needed = ["N", "rho", "alpha", "beta"]
    for m in ("bitwise",) + KINDS:
        needed += list(time_cols(m))
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}\nAvailable: {list(df.columns)}")

    # Speed-ups from the median times (np.fmin ignores NaN).
    t_bits = np.fmin(df[time_cols("bitwise")[0]], df[time_cols("bitwise")[1]])
    for k in KINDS:
        t_cl = np.fmin(df[time_cols(k)[0]], df[time_cols(k)[1]])
        df[f"speedup_{k}"] = t_cl / t_bits

    print("Available values:", file=sys.stderr)
    for k in ("N", "rho", "alpha", "beta"):
        print(f"  {k}: {sorted(df[k].unique())}", file=sys.stderr)

    methods = {
        "bitwise": "bitwise",
        "indep": "classic indep",
        "shared": "classic shared",
    }
    speed_lab = {
        k: rf"Speed-up vs classic {k}" for k in KINDS
    }

    print("Figures:")

    # ---- Plot 1 : symbol grids ----
    N = snap(df, "N", N_1)
    beta = snap(df, "beta", BETA_1)
    sub = select(df, {"N": N, "beta": beta})
    for m, lab in methods.items():
        symbol_map(sub, "rho", "alpha", m, f"best_algo_{m}_alpha_rho",
                   rf"Fastest algorithm ({lab}), $N={N:g}$, $\beta={beta:g}$",
                   outdir)

    # ---- Plot 2 : speed-up vs beta (N, rho, alpha fixed) ----
    N = snap(df, "N", N_2)
    rho = snap(df, "rho", RHO_2)
    alpha = snap(df, "alpha", ALPHA_2)
    sub = select(df, {"N": N, "rho": rho, "alpha": alpha})
    for k in KINDS:
        beta_curves(
            [("", sub)], f"speedup_{k}",
            f"speedup_vs_beta_{k}", speed_lab[k],
            rf"$N={N:g}$, $\rho={rho:g}$, $\alpha={alpha:g}$", outdir,
        )

    # ---- Plot 3 : speed-up vs beta, several alpha (N, rho fixed) ----
    N = snap(df, "N", N_3)
    rho = snap(df, "rho", RHO_3)
    sub = select(df, {"N": N, "rho": rho})
    if ALPHAS_3 is None:
        alphas = sorted(sub["alpha"].unique())
    else:
        alphas = sorted({snap(df, "alpha", a) for a in ALPHAS_3})
    groups = [(rf"$\alpha={a:g}$", select(sub, {"alpha": a})) for a in alphas]
    for k in KINDS:
        beta_curves(
            groups, f"speedup_{k}",
            f"speedup_vs_beta_alphas_{k}", speed_lab[k],
            rf"$N={N:g}$, $\rho={rho:g}$", outdir, cmap_name="viridis",
        )

    # ---- Plot 4 : colour map speed-up, alpha vs rho (N, beta fixed) ----
    N = snap(df, "N", N_4)
    beta = snap(df, "beta", BETA_4)
    sub = select(df, {"N": N, "beta": beta})
    for k in KINDS:
        heatmap(sub, "rho", "alpha", f"speedup_{k}",
                f"speedup_{k}_alpha_rho", speed_lab[k],
                rf"$N={N:g}$, $\beta={beta:g}$", outdir)

    # ---- Plot 5 : colour map speed-up, N vs rho (alpha, beta fixed) ----
    alpha = snap(df, "alpha", ALPHA_5)
    beta = snap(df, "beta", BETA_5)
    sub = select(df, {"alpha": alpha, "beta": beta})
    for k in KINDS:
        heatmap(sub, "rho", "N", f"speedup_{k}",
                f"speedup_{k}_N_rho", speed_lab[k],
                rf"$\alpha={alpha:g}$, $\beta={beta:g}$", outdir)


if __name__ == "__main__":
    main()