#!/usr/bin/env python3
"""
Figures benchmark classic vs bitwise -- version "article scientifique".
All computations use the MEDIAN times.

  1. 3 symbol grids per beta (alpha vs rho): fastest algorithm (overlaps = circle,
     neighbors = square) for bitwise / classic indep / classic shared.
  2. 2 curves speed-up vs beta (indep, shared): N, rho, alpha fixed.
  3. 2 curves speed-up vs beta (indep, shared): N, rho fixed, several alpha.
  4. 2 colour maps speed-up (indep, shared): alpha vs rho, N and beta fixed.
  5. 2 colour maps speed-up (indep, shared): N vs rho, alpha and beta fixed.
  6. 2 curves speed-up vs rho (indep, shared): N, beta fixed, several alpha.
  7. 3 curves overlaps time per sweep vs (1-rho)N (bitwise, indep, shared):
     N, alpha, beta fixed, with a linear fit.
  8. 2 curves speed-up vs beta (indep, shared): rho, alpha fixed, several N.

Output folders:
  figures/best_method/{bits,indep,shared}/  plot 1, one grid per beta
  figures/bitwise/      plot 7
  figures/indep/        plots 2-6 and 8, speed-up vs classic indep
  figures/shared/       plots 2-6 and 8, speed-up vs classic shared

Speed-up = min(t_classic_overlaps, t_classic_neighbors)
         / min(t_bitwise_overlaps, t_bitwise_neighbors)
(NaN ignored: if only one algorithm was measured, it is the best.)

Conventions "article":
  - figures are produced at their FINAL size (one column = 3.4 in = 86 mm),
    so that 8 pt text stays 8 pt in the document. Include them WITHOUT rescaling
    (\\includegraphics[width=\\columnwidth]{...}).
  - vector PDF with embedded TrueType fonts (fonttype 42), no title
    (the caption goes in the LaTeX), colour-blind-safe colours.
  - layout handled by constrained layout (matplotlib >= 3.7); no bbox_inches="tight",
    so the saved size is exactly the requested one.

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
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Patch

DEFAULT_CSV = "speedup_fine.csv"
STAT = "median"
AGG = "median"
SWEEPS_PER_TIMING = 1    # nombre de sweeps couverts par un temps du CSV
TIME_UNIT = ""           # ex. "ns" ou "ms" -> "time per sweep (ns)" ; "" = rien

# ---- tailles (pouces) : adapter à la classe LaTeX utilisée -------------------
COL_W = 3.4              # une colonne (APS/PRL/IOP ~ 3.4 in = 86 mm)
DBL_W = 7.0              # pleine largeur (non utilisé par défaut)
WRITE_PNG = False        # aperçu PNG en plus du PDF
OVERWRITE = False         # regénérer aussi les figures déjà présentes (plot 1)

MARKERS = ["o", "s", "D", "^", "v", "P", "X"]
PRETTY = {
    "rho": r"$\rho$",
    "alpha": r"$\alpha$",
    "beta": r"$\beta$",
    "N": r"$N$",
}
# Palette Okabe-Ito (lisible par les daltoniens et en niveaux de gris)
C_OV, C_NE = "#0072B2", "#B40101"         # symboles : bleu / vermillon
BG_OV, BG_NE = "#d9e8f4", "#f9cfcf"       # fonds pastel correspondants
C_LINE = "#0072B2"
C_ALT = "#D55E00"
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
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",          # utilisé si usetex indisponible
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,

        # tailles de texte : valeurs FINALES dans le document
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,

        # ticks vers l'intérieur, des 4 côtés
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,

        "axes.linewidth": 0.6,
        "axes.labelpad": 2,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,

        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.labelspacing": 0.25,
        "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.4,

        # fichiers
        "pdf.fonttype": 42,                # polices TrueType embarquées
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def pretty(name):
    return PRETTY.get(name, name)


def fmt_val(v):
    s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def tag(**params):
    """Suffixe de nom de fichier : tag(N=1024, beta=1) -> 'N1024_beta1'."""
    return "_".join(f"{k}{v:g}" for k, v in params.items())


def new_fig(width, height):
    return plt.subplots(figsize=(width, height), layout="constrained")


def save(fig, outdir, name):
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    if WRITE_PNG:
        fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300)
    folder = os.path.join(os.path.basename(os.path.dirname(outdir)),
                          os.path.basename(outdir))
    print(f"  -> {folder}/{name}.pdf" + (" / .png" if WRITE_PNG else ""))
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


def thin_labels(values, max_labels):
    """Labels de ticks : on n'en garde qu'un sur `step` (le dernier est toujours gardé)
    pour rester horizontaux et lisibles, plutôt que de les incliner."""
    n = len(values)
    step = int(np.ceil(n / max_labels)) if n > max_labels else 1
    return [f"{v:g}" if (n - 1 - i) % step == 0 else "" for i, v in enumerate(values)]


def grid_axes(ax, X, Y, x, y, max_x=9, max_y=10):
    nx, ny = len(X), len(Y)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xticks(np.arange(nx))
    ax.set_xticklabels(thin_labels(X, max_x))
    ax.set_yticks(np.arange(ny))
    ax.set_yticklabels(thin_labels(Y, max_y))
    ax.tick_params(axis="both", which="both", length=0)
    ax.minorticks_off()
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(pretty(y))


def symbol_map(df, x, y, method, name, outdir):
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

    W = COL_W
    H = float(np.clip(0.13 * ny + 1.0, 2.0, 3.6)) + 0.35   # +0.35 : légende
    # deux rangées : la grille, puis une fine rangée vide qui accueille la légende
    # (compatible avec matplotlib < 3.7, où loc="outside ..." n'existe pas)
    LEG_H = 0.35
    fig, (ax, ax_leg) = plt.subplots(
        2, 1, figsize=(W, H), layout="constrained",
        gridspec_kw={"height_ratios": [H - LEG_H, LEG_H]},
    )
    ax_leg.axis("off")

    # fond pastel : 0 = overlaps, 1 = neighbors, vide = non mesuré
    cls = np.full(T_ov.shape, np.nan)
    cls[ov_wins], cls[ne_wins] = 0, 1
    ax.pcolormesh(
        np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5,
        np.ma.masked_invalid(cls), cmap=ListedColormap([BG_OV, BG_NE]),
        vmin=0, vmax=1, edgecolors="white", linewidth=0.8, zorder=1,
    )

    # taille des symboles : proportionnelle à la taille d'une cellule (en points)
    ax_w, ax_h = (W - 0.65) * 72, (H - 1.0) * 72
    cell = min(ax_w / nx, ax_h / ny)
    s_circle = float(np.clip((0.55 * cell) ** 2, 4, 45))
    s_square = float(np.clip((0.45 * cell) ** 2, 3, 38))
    for mask, m, c, size in ((ov_wins, "o", C_OV, s_circle),
                             (ne_wins, "s", C_NE, s_square)):
        ii, jj = np.where(mask)
        ax.scatter(jj, ii, marker=m, s=size, color=c, linewidths=0, zorder=3)

    # frontière entre les deux régions
    cell_boundary(ax, cls, color="0.15", lw=1.0, zorder=4)

    grid_axes(ax, col.values.astype(float), idx.values.astype(float), x, y)

    handles = [
        (Patch(facecolor=bg, edgecolor="none"),
         Line2D([], [], ls="", marker=m, ms=5, color=c, markeredgewidth=0))
        for bg, m, c in ((BG_OV, "o", C_OV), (BG_NE, "s", C_NE))
    ]
    # légende centrée dans la rangée du bas
    ax_leg.legend(handles=handles, labels=["overlaps", "neighbors"],
                  loc="center", ncol=2, frameon=False,
                  handlelength=1.6, handleheight=1.2, columnspacing=2.0,
                  borderaxespad=0)
    save(fig, outdir, name)


def heatmap(df, x, y, zcol, name, label, outdir):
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

    fig, ax = new_fig(COL_W, float(np.clip(0.13 * ny + 1.0, 2.0, 3.4)))
    mesh = ax.pcolormesh(
        np.arange(nx), np.arange(ny), np.ma.masked_invalid(Z),
        shading="nearest", cmap="viridis", norm=Normalize(vmin, vmax),
        edgecolors="face", linewidth=0.3, rasterized=True,
    )
    grid_axes(ax, X, Y, x, y)

    # boundary speed-up = 1 when the map straddles 1
    if vmin < 1 < vmax:
        above = np.where(np.isfinite(Z), Z >= 1, np.nan)
        if cell_boundary(ax, above, color="black", lw=1.4, zorder=5):
            ax.legend(handles=[Line2D([], [], color="black", lw=1.4,
                                      label="speed-up $=1$")],
                      loc="upper right", frameon=True, framealpha=0.9,
                      edgecolor="0.7", fancybox=False, borderpad=0.3)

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
    """
    Curves zcol vs x. groups = list of (label, sub-dataframe).
    A single group -> single curve.
    """
    groups = [(l, s) for l, s in groups if s[x].nunique() >= 2]
    if not groups:
        print(f"  [skip] {name}: not enough {x} values")
        return

    n = len(groups)
    if cmap_name is None or n == 1:
        palette = [C_LINE] * n
    else:
        palette = plt.get_cmap(cmap_name)(np.linspace(0.05, 0.85, n))

    fig, ax = new_fig(COL_W, 0.78 * COL_W)
    for i, (lab, s) in enumerate(groups):
        c = s.groupby(x)[zcol].agg(AGG).sort_index()
        ax.plot(c.index, c.values, marker=MARKERS[i % len(MARKERS)],
                color=palette[i], label=lab or None)

    lo, hi = ax.get_ylim()
    if lo < 1 < hi:
        ax.axhline(1.0, color="k", lw=0.5, ls=":", zorder=0)

    if x == "beta":
        ax.set_xscale("log")   # seul beta est en log, le speed-up reste linéaire
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(ylabel)
    if n > 1:
        ax.legend(loc="best", ncol=2 if n > 6 else 1)

    save(fig, outdir, name)


def nonneighbor_plot(df, method, N, alpha, beta, name, outdir):
    """
    Overlaps time per sweep of `method` vs x = (1-rho)N (number of non-neighbors).
    Linear fit on x > 0 only: rho = 1 runs another routine (pure overlaps),
    so that point tests the extrapolation.
    """
    col = time_cols(method)[0]
    c = df.groupby("rho")[col].agg(AGG).dropna()
    x = (1.0 - c.index.values.astype(float)) * N
    order = np.argsort(x)
    x, t = x[order], c.values[order] / SWEEPS_PER_TIMING

    fit = x > 1e-9
    if fit.sum() < 3:
        print(f"  [skip] {name}: not enough rho values")
        return
    b, a = np.polyfit(x[fit], t[fit], 1)
    r2 = 1 - np.sum((t[fit] - a - b * x[fit]) ** 2) / np.sum((t[fit] - t[fit].mean()) ** 2)
    P = alpha * N

    fig, ax = new_fig(COL_W, 0.78 * COL_W)
    xx = np.linspace(0, x.max(), 200)
    ax.plot(xx, a + b * xx, color="0.3", lw=0.8, label=rf"linear fit, $R^2={r2:.3f}$")
    ax.plot(x[fit], t[fit], ls="", marker="o", ms=3.5, color=C_LINE,
            label="overlaps + non-neighbors")
    if (~fit).any():
        ax.plot(x[~fit], t[~fit], ls="", marker="^", ms=4.5, color=C_ALT,
                label="pure overlaps")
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
        print(f"  [fit {method}] t = a + b x : a = {a:.4g}, b = {b:.4g}, "
              f"t(x=P)/a = {1 + b * P / a:.2f}, R2 = {r2:.3f}")
    else:
        print(f"  [fit {method}] ordonnée à l'origine négative ou nulle : a = {a:.4g}")


def alpha_groups(df, alphas):
    """[(label, sub-dataframe)] ; alphas=None -> all values in df."""
    if alphas is None:
        values = sorted(df["alpha"].unique())
    else:
        values = sorted({snap(df, "alpha", a) for a in alphas})
    return [(rf"$\alpha={a:g}$", select(df, {"alpha": a})) for a in values]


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

    # Plot 1 : grilles de symboles (alpha vs rho) -- N fixé, un plot par beta
    N_1 = "max"
    BETAS_1 = None           # liste, ex. [0.5, 1.0, 2.0] ; None = tous

    RHO_MIN_1, RHO_MAX_1 = 0.5, 1.0

    # Plot 2 : speed-up vs beta -- N, rho, alpha fixés
    N_2, RHO_2, ALPHA_2 = "max", 1.0, 0.1

    # Plot 3 : speed-up vs beta, plusieurs alpha -- N, rho fixés
    N_3, RHO_3 = "max", 0.5
    ALPHAS_3 = [0.05, 0.1, 0.2, 0.4, 0.8]   # liste, ex. [0.05, 0.1, 0.2] ; None = tous

    # Plot 4 : color plot speed-up (alpha vs rho) -- N et beta fixés
    N_4, BETA_4 = "max", 1.0

    # Plot 5 : color plot speed-up (N vs rho) -- alpha et beta fixés
    ALPHA_5, BETA_5 = 0.1, 1.0

    # Plot 6 : speed-up vs rho, plusieurs alpha -- N et beta fixés
    N_6, BETA_6 = "max", 1.0
    ALPHAS_6 = [0.05, 0.1, 0.2, 0.4, 0.8]   # None = tous

    # Plot 7 : temps (bitwise, indep, shared) vs (1-rho)N -- N, alpha, beta fixés
    N_7, ALPHA_7, BETA_7 = "max", 0.05, 1.0

    # Plot 8 : speed-up vs beta, plusieurs N -- rho, alpha fixés
    RHO_8, ALPHA_8 = 0.5, 0.1
    NS_8 = None              # liste, ex. [256, 512, 1024] ; None = tous

    # =======================================================================

    set_style(True)
    df = pd.read_csv(csv)
    root = os.path.join(os.path.dirname(os.path.abspath(csv)), "figures")
    outdirs = {k: os.path.join(root, k) for k in KINDS + ("bitwise",)}
    # sous-dossiers de best_method : méthode -> nom du dossier
    best_dirs = {m: os.path.join(root, "best_method", sub_name)
                 for m, sub_name in (("bitwise", "bits"), ("indep", "indep"),
                                     ("shared", "shared"))}
    for d in list(outdirs.values()) + list(best_dirs.values()):
        os.makedirs(d, exist_ok=True)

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

    methods = ("bitwise",) + KINDS
    speed_lab = {k: rf"Speed-up vs classic {k}" for k in KINDS}

    print("Figures:")

    # ---- Plot 1 : symbol grids, one per beta and per method ----
    N = snap(df, "N", N_1)
    sub_N = select(df, {"N": N})
    if BETAS_1 is None:
        betas = sorted(sub_N["beta"].unique())
    else:
        betas = sorted({snap(sub_N, "beta", v) for v in BETAS_1})
    for beta in betas:
        sub = select(sub_N, {"beta": beta})
        sub = sub[sub["rho"].between(RHO_MIN_1 - 1e-9, RHO_MAX_1 + 1e-9)]
        for m in methods:
            name = f"best_algo_{m}_alpha_rho_{tag(N=N, beta=beta)}"
            path = os.path.join(best_dirs[m], name)
            if (not OVERWRITE and os.path.exists(path + ".pdf")
                    and os.path.exists(path + ".png")):
                continue
            symbol_map(sub, "rho", "alpha", m, name, best_dirs[m])

    # ---- Plot 2 : speed-up vs beta (N, rho, alpha fixed) ----
    N = snap(df, "N", N_2)
    rho = snap(df, "rho", RHO_2)
    alpha = snap(df, "alpha", ALPHA_2)
    sub = select(df, {"N": N, "rho": rho, "alpha": alpha})
    for k in KINDS:
        line_curves(
            [("", sub)], "beta", f"speedup_{k}",
            f"speedup_vs_beta_{k}_{tag(N=N, rho=rho, alpha=alpha)}",
            speed_lab[k], outdirs[k],
        )

    # ---- Plot 3 : speed-up vs beta, several alpha (N, rho fixed) ----
    N = snap(df, "N", N_3)
    rho = snap(df, "rho", RHO_3)
    groups = alpha_groups(select(df, {"N": N, "rho": rho}), ALPHAS_3)
    for k in KINDS:
        line_curves(
            groups, "beta", f"speedup_{k}",
            f"speedup_vs_beta_alphas_{k}_{tag(N=N, rho=rho)}",
            speed_lab[k], outdirs[k], cmap_name="viridis",
        )

    # ---- Plot 4 : colour map speed-up, alpha vs rho (N, beta fixed) ----
    N = snap(df, "N", N_4)
    beta = snap(df, "beta", BETA_4)
    sub = select(df, {"N": N, "beta": beta})
    for k in KINDS:
        heatmap(sub, "rho", "alpha", f"speedup_{k}",
                f"speedup_{k}_alpha_rho_{tag(N=N, beta=beta)}",
                speed_lab[k], outdirs[k])

    # ---- Plot 5 : colour map speed-up, N vs rho (alpha, beta fixed) ----
    alpha = snap(df, "alpha", ALPHA_5)
    beta = snap(df, "beta", BETA_5)
    sub = select(df, {"alpha": alpha, "beta": beta})
    for k in KINDS:
        heatmap(sub, "rho", "N", f"speedup_{k}",
                f"speedup_{k}_N_rho_{tag(alpha=alpha, beta=beta)}",
                speed_lab[k], outdirs[k])

    # ---- Plot 6 : speed-up vs rho, several alpha (N, beta fixed) ----
    N = snap(df, "N", N_6)
    beta = snap(df, "beta", BETA_6)
    groups = alpha_groups(select(df, {"N": N, "beta": beta}), ALPHAS_6)
    for k in KINDS:
        line_curves(
            groups, "rho", f"speedup_{k}",
            f"speedup_vs_rho_alphas_{k}_{tag(N=N, beta=beta)}",
            speed_lab[k], outdirs[k], cmap_name="viridis",
        )

    # ---- Plot 7 : overlaps time vs number of non-neighbors ----
    N = snap(df, "N", N_7)
    alpha = snap(df, "alpha", ALPHA_7)
    beta = snap(df, "beta", BETA_7)
    sub = select(df, {"N": N, "alpha": alpha, "beta": beta})
    for m in ("bitwise",) + KINDS:
        nonneighbor_plot(sub, m, N, alpha, beta,
                         f"time_{m}_vs_nonneighbors_{tag(N=N, alpha=alpha, beta=beta)}",
                         outdirs[m])

    # ---- Plot 8 : speed-up vs beta, several N (rho, alpha fixed) ----
    rho = snap(df, "rho", RHO_8)
    alpha = snap(df, "alpha", ALPHA_8)
    sub = select(df, {"rho": rho, "alpha": alpha})
    if NS_8 is None:
        Ns = sorted(sub["N"].unique())
    else:
        Ns = sorted({snap(sub, "N", v) for v in NS_8})
    groups = [(rf"$N={n:g}$", select(sub, {"N": n})) for n in Ns]
    for k in KINDS:
        line_curves(
            groups, "beta", f"speedup_{k}",
            f"speedup_vs_beta_N_{k}_{tag(rho=rho, alpha=alpha)}",
            speed_lab[k], outdirs[k], cmap_name="viridis",
        )


if __name__ == "__main__":
    main()