#!/usr/bin/env python3
"""
Figures et tableau récapitulatif, temps par sweep : (t_total - t_init) / n_sweeps.
Paramètres et données : make_plots_norm.py (à garder dans le même dossier).

python make_plots.py speedup.csv [speedup_2.csv ...] -i init_times.csv -o results
"""
import argparse
import os
import shutil
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.patches import Patch
from matplotlib.colors import LogNorm
from itertools import combinations

from make_plots_norm import *

WRITE_PNG = False
KEEP_BEST = False # --keep-best : ne pas réécrire les grilles best_method
TITLE_VALUES = {}  # paramètres fixés de la figure en cours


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

def fmt_val(v):
    s = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def legend_above(ax, handles):
    """Légende sans cadre, placée entre le titre et les axes."""
    ncol = min(len(handles), 2)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
              frameon=False, columnspacing=1.2, borderaxespad=0.2)
    ax._title_pad = 30 if len(handles) > ncol else 18


def save(fig, outdir, name):
    ax = fig.axes[0]
    title = ", ".join(f"{pretty(k)[:-1]} = {v:g}$" for k, v in TITLE_VALUES.items())
    ax.set_title(title, fontsize=9, pad=getattr(ax, "_title_pad", 4))
    w, h = fig.get_size_inches()
    fig.set_size_inches(w, h + 0.3)  # place pour le titre et la légende
    fig.savefig(os.path.join(outdir, f"{name}.pdf"))
    if WRITE_PNG:
        fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300)
    folder = os.path.join(os.path.basename(os.path.dirname(outdir)), os.path.basename(outdir))
    print(f"  -> {folder}/{name}.pdf" + (" / .png" if WRITE_PNG else ""))
    plt.close(fig)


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
    return [(f"{pretty(col)[:-1]} = {v:g}$", select(df, {col: v})) for v in avail]


def make_pivot(sub, x, y, zcol):
    return sub.pivot_table(index=y, columns=x, values=zcol, aggfunc=AGG).sort_index().sort_index(axis=1)


def method_legend_handles():
    return [
        Line2D([], [], ls="", marker="s", ms=5, mfc="none", mec="black", label="Bitwise: neighbors"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="none", mec="black", label="Bitwise: overlaps"),
    ]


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
        (Patch(facecolor=bg, edgecolor="none"), Line2D([], [], ls="", marker=m, ms=5, mfc=c, mec=c))
        for bg, m, c in ((BG_NE, "s", C_NE), (BG_OV, "o", C_OV))
    ]
    ax_leg.legend(handles, ["neighbors", "overlaps"], loc="center", ncol=2, frameon=False,
                  handlelength=1.4, handleheight=1.4, columnspacing=2.0, borderaxespad=0)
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
    norm = LogNorm(vmin=vmin, vmax=vmax)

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
    legend_above(ax, handles)

    cb = fig.colorbar(mesh, ax=ax, shrink=0.95, pad=0.02, aspect=25)
    cb.outline.set_linewidth(0.6)
    ticks = np.geomspace(vmin, vmax, 7)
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


    ax.set_xscale("log")
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.set_xlabel(pretty(x))
    ax.set_ylabel(ylabel)

    if groups[0][0]:
        group_legend = ax.legend(loc="best", ncol=2 if n > 3 else 1)
        ax.add_artist(group_legend)

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=np.arange(1, 10)))
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    #ax.set_ylim(bottom=1)

    if x in ("rho", "alpha"):  # log sous x0, linéaire au-dessus
        x0 = 0.2
        fwd = lambda v: np.where(v < x0, np.log(np.maximum(v, 1e-12) / x0), v / x0 - 1)
        inv = lambda u: np.where(u < 0, x0 * np.exp(np.minimum(u, 0)), x0 * (u + 1))
        ax.set_xscale("function", functions=(fwd, inv))
        lo, hi = ax.get_xlim()
        ticks = (0.001, 0.002, 0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 1)
        ax.xaxis.set_major_locator(ticker.FixedLocator([t for t in ticks if lo <= t <= hi]))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(True, lw=0.3, alpha=0.4)

    legend_above(ax, method_legend_handles())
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


# ---------------------------------------------------------------------------
# FIGURES
# ---------------------------------------------------------------------------

def figures(df, root):
    outdirs = {k: os.path.join(root, "figures", k) for k in METHODS}
    best = {m: os.path.join(root, "figures", "best_method", m) for m in METHODS}
    for d in (*outdirs.values(), *best.values()):
        os.makedirs(d, exist_ok=True)

    def pick(specs):
        TITLE_VALUES.clear()
        try:
            v, s = drill(df, specs)
        except ValueError as e:
            print(f"  [skip] {e}")
            return None, None
        TITLE_VALUES.update(v)
        return v, s

    lab = {k: rf"Speed-up vs classic {k}" for k in KINDS}

    # 1. Grilles "best method" (cases indécises laissées blanches)
    if KEEP_BEST:
        print("Best method skipped")
    else:
        v, sN = pick([("N", N_1)])
        if v:
            betas = sorted(sN.beta.unique()) if BETAS_1 is None else sorted({snap(sN, "beta", b) for b in BETAS_1})
            for beta in betas:
                sub = select(sN, {"beta": beta})
                sub = sub[sub.rho.between(RHO_MIN_1, RHO_MAX_1)]
                TITLE_VALUES.clear()
                TITLE_VALUES.update(N=v["N"], beta=beta)
                for m in METHODS:
                    s = sub.copy()
                    s.loc[s[f"method_{prefix(m)}"] == "", list(time_cols(m))] = np.nan
                    s = trim_plateau(s, m)
                    if len(s):
                        name = f"best_algo_{m}_alpha_rho_{tag(N=v['N'], beta=beta)}"
                        symbol_map(s, "rho", "alpha", m, name, best[m])

    # 3, 6, 8. Familles de courbes
    for fixed, gcol, gvals, xcol, stem in (
        ([("N", N_3), ("rho", RHO_3)], "alpha", ALPHAS_3, "beta", "speedup_vs_beta_alphas"),
        ([("N", N_6), ("beta", BETA_6)], "alpha", ALPHAS_6, "rho", "speedup_vs_rho_alphas"),
        ([("rho", RHO_8), ("alpha", ALPHA_8)], "N", NS_8, "beta", "speedup_vs_beta_N"),
        ([("alpha", HEATMAP_FIXED["alpha"]), ("beta", HEATMAP_FIXED["beta"])], "N", None, "rho", "speedup_vs_rho_N"),
    ):
        v, s = pick(fixed)
        if v:
            groups = param_groups(s, gcol, gvals)
            for k in KINDS:
                line_curves(groups, xcol, f"speedup_{k}", f"{stem}_{k}_{tag(**v)}", lab[k], outdirs[k], "viridis")

        # 4. Cartes : une par couple ; l'axe avec le moins de valeurs en ordonnée
    for x, y in combinations(("rho", "alpha", "beta", "N"), 2):
        v, s = pick([(k, val) for k, val in HEATMAP_FIXED.items() if k not in (x, y)])
        if v:
            # exception : entre rho et alpha, rho reste toujours en abscisse
            if (x, y) != ("rho", "alpha") and s[y].nunique() > s[x].nunique():
                x, y = y, x
            for k in KINDS:
                heatmap(s, x, y, f"speedup_{k}", f"speedup_{k}_{x}_{y}_{tag(**v)}", lab[k], outdirs[k])


def figures_betamean(df, root):
    """Versions moyennées sur beta >= BETA_MEAN_MIN des figures à beta fixé."""
    outdirs = {k: os.path.join(root, "figures", k) for k in METHODS}
    best = {m: os.path.join(root, "figures", "best_method", m) for m in METHODS}

    d = df[df.beta >= BETA_MEAN_MIN - 1e-9].copy()
    for m in METHODS:  # les cases indécises ne comptent pas
        d.loc[d[f"method_{prefix(m)}"] == "", list(time_cols(m))] = np.nan
    d["bitwise_neighbors_used"] = d["bitwise_neighbors_used"].astype(float)
    cols = [c for m in METHODS for c in time_cols(m)]
    cols += [f"speedup_{k}" for k in KINDS] + ["bitwise_neighbors_used"]
    d = d.groupby(["N", "rho", "alpha"], as_index=False)[cols].mean()

    lab = {k: rf"Speed-up vs classic {k}" for k in KINDS}
    end = f"_betamean{BETA_MEAN_MIN:g}"

    def pick(specs):
        TITLE_VALUES.clear()
        try:
            v, s = drill(d, specs)
        except ValueError as e:
            print(f"  [skip] {e}")
            return None, None
        TITLE_VALUES.update(v)
        TITLE_VALUES[r"$\beta_{\min}^{\mathrm{mean}}$"] = BETA_MEAN_MIN
        return v, s

    # Grilles best method
    if not KEEP_BEST:
        v, s = pick([("N", N_1)])
        if v:
            s = s[s.rho.between(RHO_MIN_1, RHO_MAX_1)]
            for m in METHODS:
                symbol_map(trim_plateau(s, m), "rho", "alpha", m, f"best_algo_{m}_alpha_rho_N{v['N']:g}{end}", best[m])

    # Courbes selon rho
    for fixed, gcol, gvals, stem in (
        ([("N", N_6)], "alpha", ALPHAS_6, "speedup_vs_rho_alphas"),
        ([("alpha", HEATMAP_FIXED["alpha"])], "N", None, "speedup_vs_rho_N"),
    ):
        v, s = pick(fixed)
        if v:
            groups = param_groups(s, gcol, gvals)
            for k in KINDS:
                line_curves(groups, "rho", f"speedup_{k}", f"{stem}_{k}_{tag(**v)}{end}", lab[k], outdirs[k], "viridis")

    # Cartes sans beta en axe
    for x, y in combinations(("rho", "alpha", "N"), 2):
        v, s = pick([(k, val) for k, val in HEATMAP_FIXED.items() if k not in (x, y, "beta")])
        if v:
            if (x, y) != ("rho", "alpha") and s[y].nunique() > s[x].nunique():
                x, y = y, x
            for k in KINDS:
                heatmap(s, x, y, f"speedup_{k}", f"speedup_{k}_{x}_{y}_{tag(**v)}{end}", lab[k], outdirs[k])

def main():
    global WRITE_PNG, KEEP_BEST
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+", help="one or more speedup CSV files")
    p.add_argument("-i", "--init", default=DEFAULT_INIT_CSV)
    p.add_argument("-o", "--out", help="default: folder of the first CSV")
    p.add_argument("--png", action="store_true")
    p.add_argument("--keep-best", action=argparse.BooleanOptionalAction, default=KEEP_BEST,
                   help="skip best_method grids")
    p.add_argument("--no-tex", action="store_true")
    p.add_argument("--table-only", action="store_true")
    a = p.parse_args()
    a.out = a.out or os.path.dirname(os.path.abspath(a.csv[0]))
    os.makedirs(a.out, exist_ok=True)

    df, bad = load(a.csv, a.init)
    df = decide(df, bad)
    write_summary(df, os.path.join(a.out, SUMMARY_NAME))

    if not a.table_only:
        WRITE_PNG, KEEP_BEST = a.png, a.keep_best
        set_style(not a.no_tex)
        figures(df, a.out)
        figures_betamean(df, a.out)


def trim_plateau(s, method, keep=3, tol=1):
    """Aux petits alpha, là où la frontière en rho ne bouge pas : ne garde que les `keep` plus hauts."""
    c_ov, c_ne = time_cols(method)
    ov, ne, bit = (make_pivot(s, "rho", "alpha", c) for c in (c_ov, c_ne, "bitwise_neighbors_used"))
    alphas = np.sort(s.alpha.unique())
    rhos = np.sort(s.rho.unique())
    ov, ne, bit = (p.reindex(index=alphas, columns=rhos).to_numpy(float) for p in (ov, ne, bit))

    # classe de chaque case : (gagnant classique, algo bitwise) ; -1 = pas de mesure
    ov_wins = np.isfinite(ov) & (~np.isfinite(ne) | (ov <= ne))
    code = 2 * ov_wins + (bit >= 0.5)
    code[~np.isfinite(ov) & ~np.isfinite(ne)] = -1

    # en partant du plus petit alpha : lignes identiques à celle du bas
    ref, j = code[0], 1
    while j < len(alphas) and np.sum((code[j] != ref) & (code[j] >= 0) & (ref >= 0)) <= tol:
        j += 1

    # du plateau [0, j) on ne garde que les `keep` alpha les plus hauts
    # plateau du haut : lignes identiques à celle de alpha max
    n, top = len(alphas), code[-1]
    i = n - 1
    while i > j and np.sum((code[i - 1] != top) & (code[i - 1] >= 0) & (top >= 0)) <= tol:
        i -= 1

    haut = np.linspace(i, n - 1, min(keep, n - i)).round().astype(int)  # bas, milieu, haut
    gardes = sorted(set(range(max(0, j - keep), i)) | set(haut))
    return s[s.alpha.isin(alphas[gardes])]

if __name__ == "__main__":
    main()