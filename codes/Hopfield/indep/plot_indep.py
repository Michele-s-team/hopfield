#!/usr/bin/env python3

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

# ============================================================
# CONFIG
# ============================================================

ROOT = Path("../../../results/Hopfield/indep")

OBS = "am"                # "am" (m*) ou "m2"
BETA_SELECTION = [1, 4, 20] # None -> tous les beta
N_SELECTION = None        # None -> tous les N

ALPHA_C = 0.138           # AGS, T = 0, N -> infini
V_MIN = 1e-20             # en dessous : aucune fluctuation, rho indéfini

USE_TEX = True            # False si LaTeX n'est pas installé
PLOT_PNG = False          # True -> sauve aussi les PNG (les PDF sont toujours sauvés)
SKIP_FIRST_ALPHA = 0      # nombre de premiers alpha ignorés (0 -> tous)

# éclaircissement de la grille autour de alpha_c (None -> désactivé)
THIN_WINDOW = 0.5        # demi-largeur de la zone éclaircie autour de ALPHA_C
THIN_MIN_SPACING = 0.01  # écart minimal entre deux alpha gardés dans cette zone
ALPHA_EXCLUDE = []        # alpha à retirer explicitement (ex. [0.1357, 0.1406])

PLOT_SINGLE = False       # une figure par (beta, N), comme avant
PLOT_STACKED = True       # une figure par N, tous les beta empilés (rho bits/indep + test F)
PLOT_GRID_3 = False       # figures à 3 subplots accolés (1 par beta, pour chaque N)

# --- test F ---
F_TEST = True
N_REP = 64                # nombre de répliques par run
ALPHA_TEST = 0.05         # niveau du test (p unilatéral) et des IC (1 - ALPHA_TEST)
R_RUNS = 50               # nombre de runs, utilisé si le CSV n'a pas de colonne R
RUNS_COLS = ["n_runs", "R", "n_run", "runs", "nruns", "n_samples"]

KEYS = ["beta", "N", "alpha"]

# ============================================================

mpl.rcParams.update({
    "text.usetex": USE_TEX, "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.formatter.use_mathtext": True,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.minor.size": 3, "ytick.minor.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8,
    "legend.handlelength": 2.0, "legend.labelspacing": 0.3,
    "legend.handletextpad": 0.5,
    "font.size": 10, "axes.labelsize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 1.2,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})
if USE_TEX:
    mpl.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"

MS, EW, CS = 5.0, 0.6, 2

STYLE = {
    "bits":   ("bitwise",     "#1f77b4", "o"),
    "nobits": ("independent", "#d62728", "s"),
}


# ============================================================
# DATA
# ============================================================

def summary_file(method):
    return ROOT / method / "moments" / "mstar_summary.csv"


def thin_near_alpha_c(alphas, center, window, spacing):
    """Dans |alpha - center| <= window, garde les alpha les plus proches de center d'abord
    et n'ajoute un point que s'il est à au moins `spacing` de ceux déjà gardés."""
    alphas = sorted(set(alphas))
    inside = [a for a in alphas if abs(a - center) <= window]
    outside = [a for a in alphas if abs(a - center) > window]
    kept = []
    for a in sorted(inside, key=lambda v: abs(v - center)):
        if all(abs(a - k) >= spacing - 1e-12 for k in kept):
            kept.append(a)
    return set(outside) | set(kept)


def select_alphas(raw):
    """Choisit, pour chaque (beta, N), les alpha gardés (grille commune aux deux modèles) :
    1) retire les SKIP_FIRST_ALPHA plus petits, 2) retire ALPHA_EXCLUDE,
    3) éclaircit autour de ALPHA_C. Même sélection pour rho et pour le test F."""
    grid = {}
    for df in raw.values():
        for b, n, a in zip(df["beta"], df["N"], df["alpha"]):
            grid.setdefault((round(float(b), 9), int(n)), set()).add(round(float(a), 9))

    excl = {round(float(a), 9) for a in ALPHA_EXCLUDE}
    keep = {}
    for key, alphas in grid.items():
        a = sorted(alphas)[SKIP_FIRST_ALPHA:]
        a = [x for x in a if x not in excl]
        if THIN_WINDOW and THIN_MIN_SPACING:
            a = thin_near_alpha_c(a, ALPHA_C, THIN_WINDOW, THIN_MIN_SPACING)
        keep[key] = set(a)

    out = {}
    for method, df in raw.items():
        mask = np.array([round(float(a), 9) in keep[(round(float(b), 9), int(n))]
                         for b, n, a in zip(df["beta"], df["N"], df["alpha"])], dtype=bool)
        out[method] = df[mask]
    return out


def load_data():

    raw = {}

    for method in STYLE:

        f = summary_file(method)

        if not f.exists():
            print(f"[WARN] Missing file: {f}")
            continue

        df = pd.read_csv(f)

        if BETA_SELECTION is not None:
            sel = np.atleast_1d(BETA_SELECTION).astype(float)
            keep = np.isclose(df["beta"].to_numpy(float)[:, None], sel[None, :]).any(axis=1)
            df = df[keep]
        if N_SELECTION is not None:
            df = df[df["N"].isin(np.atleast_1d(N_SELECTION))]

        raw[method] = df

    if not raw:
        raise FileNotFoundError("No summary file found")

    raw = select_alphas(raw)

    data = {}
    for method, df in raw.items():
        undefined = df[f"V_{OBS}"] <= V_MIN
        if undefined.any():
            print(f"[{method}] {undefined.sum()} point(s) sans fluctuation, "
                  "non tracé(s)")
        data[method] = df[~undefined]

    return data


# ============================================================
# PLOT HELPERS
# ============================================================

def save_fig(fig, stem, output_dir):
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    if PLOT_PNG:
        fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight")


'''def add_alpha_c_axis(ax):
    xlim = ax.get_xlim()
    if xlim[0] <= ALPHA_C <= xlim[1]:
        top = ax.twiny()
        top.set_xlim(xlim)
        top.set_xticks([ALPHA_C])
        top.set_xticklabels([r"$\alpha_c$"], fontsize=8)
        top.tick_params(direction="in", length=5, width=0.8)
        top.xaxis.set_minor_locator(ticker.NullLocator())

'''


def draw_curve(ax, alpha, y, lo, hi, color, marker, filled=None, zorder=4):
    """Courbe + barres d'erreur asymétriques [lo, hi]. filled : masque bool (plein / creux)."""
    yerr = np.nan_to_num(np.clip([y - lo, hi - y], 0, None))
    ax.plot(alpha, y, color=color, lw=1.2, zorder=zorder - 2)
    if filled is None:
        ax.errorbar(alpha, y, yerr=yerr, fmt=marker, color=color, ms=MS, lw=0,
                    elinewidth=EW, capsize=CS, capthick=EW,
                    fillstyle="none", markeredgewidth=1.0, zorder=zorder)
    else:
        ax.errorbar(alpha, y, yerr=yerr, fmt="none", ecolor=color,
                    elinewidth=EW, capsize=CS, capthick=EW, zorder=zorder - 1)
        ax.scatter(alpha[filled], y[filled], marker=marker, s=MS ** 2,
                   color=color, zorder=zorder)
        ax.scatter(alpha[~filled], y[~filled], marker=marker, s=MS ** 2,
                   facecolors="none", edgecolors=color, linewidths=1.0, zorder=zorder)


# ============================================================
# PLOT rho (bootstrap) : une figure par (beta, N)
# ============================================================

def make_figure(data, beta, N, output_dir):

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    handles = []

    for method, df in data.items():

        d = df[np.isclose(df["beta"], beta) & (df["N"] == N)].sort_values("alpha")

        if d.empty:
            continue

        label, c, mk = STYLE[method]

        alpha = d["alpha"].to_numpy(dtype=float)
        rho = d[f"rho_{OBS}"].to_numpy(dtype=float)
        lo = d[f"rho_{OBS}_lo"].to_numpy(dtype=float)
        hi = d[f"rho_{OBS}_hi"].to_numpy(dtype=float)

        # IC à 95 % (bootstrap sur les runs), asymétrique
        draw_curve(ax, alpha, rho, lo, hi, c, mk)

        handles.append(Line2D([], [], color=c, marker=mk, ls="-",
                              fillstyle="none", ms=MS, label=label))

    if not handles:
        plt.close(fig)
        return

    ax.axhline(0.0, color="#444444", lw=0.6, ls=":", zorder=0)
    ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\rho$")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    #add_alpha_c_axis(ax)

    ax.legend(handles=handles, loc="best", fontsize=6,
              title=rf"$\beta = {beta:g}$, $N = {N}$", title_fontsize=6)

    plt.tight_layout(pad=0.3)
    save_fig(fig, f"rho_{OBS}_vs_alpha_beta{beta:g}_N{N}", output_dir)
    plt.close(fig)


# ============================================================
# FIGURES EMPILEES : tous les beta sur le même graphe, un zéro par beta
# ============================================================
TICK_VAL = 0.005               # 1 tick = 0.005 en unités réelles (zoom autour de chaque 0)
GAP_TICKS = 7                # espacement entre deux axes 0 (en ticks)
GAP_TICKS_F = 9                # espacement entre deux axes 0 (en ticks)
SHIFT_TICKS = 2                # décalage global des axes 0 (en ticks)
PAD_BOT_TICKS = 1.5             # ticks supplémentaires tout en bas
PAD_TOP_TICKS = 1.5              # ticks supplémentaires tout en haut
PAD_TOP_TICKS_F = 2     
GRAD_OFFSETS = (-2, -1, 1, 2)  # les 4 ticks les plus proches de chaque 0
INCHES_PER_TICK = 0.14         # hauteur physique par tick (ajuste pour zoomer/dézoomer)

BETA_COLORS = {
    1:  "#1f77b4",
    4:  "#d62728",
    20: "#2ca02c",
}

def stacked_figure(
    N, betas, curves_of, ylabel, stem, handles, output_dir,
    GAP_TICKS=GAP_TICKS, PAD_TOP_TICKS=PAD_TOP_TICKS, use_beta_colors=False, beta_in_legend=False, 
):
    """3 courbes (ou n betas) empilées sur Y.
    Les valeurs tracées sont les VRAIES valeurs (aucune distorsion d'échelle).
    """
    betas = sorted(betas, reverse=True)
    per_beta = {b: curves_of(b) for b in betas}
    if not any(per_beta.values()):
        return

    n = len(betas)
    step = GAP_TICKS * TICK_VAL
    shift = SHIFT_TICKS * TICK_VAL

    # Offsets de chaque zéro (le plus grand beta en haut)
    offsets = [i * step - shift for i in range(n)]

    # Bornes Y fixes + marge en ticks tout en bas et tout en haut
    half_span = (GAP_TICKS / 2.0) * TICK_VAL
    ymin = -half_span - PAD_BOT_TICKS * TICK_VAL
    ymax = (n - 1) * step + half_span + PAD_TOP_TICKS * TICK_VAL

    fig_height = max(2.2, ((ymax - ymin) / TICK_VAL) * INCHES_PER_TICK)
    fig, ax = plt.subplots(figsize=(3.6, fig_height))

    fallback_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    beta_handles = []

    for idx, (off, b) in enumerate(zip(offsets, betas)):
        b_key = int(b) if float(b).is_integer() else b
        beta_color = BETA_COLORS.get(b_key, fallback_colors[idx % len(fallback_colors)])

        ax.axhline(off, color="#444444", lw=0.7, ls=":", zorder=0)

        mk_used = STYLE["bits"][2]
        for c in per_beta[b]:
            color = beta_color if use_beta_colors else c["color"]
            mk_used = c["marker"]
            draw_curve(
                ax,
                c["alpha"],
                c["y"] + off,
                c["lo"] + off,
                c["hi"] + off,
                color,
                c["marker"],
                c.get("filled"),
            )

        if beta_in_legend:
            beta_handles.append(
                Line2D([], [], color=beta_color, marker=mk_used, ls="-",
                       fillstyle="none", ms=MS, markeredgewidth=1.0,
                       label=rf"$\beta={b:g}$")
            )
        else:
            ax.text(
                1.02, off, rf"$\beta={b:g}$",
                transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7.5,
                color=beta_color if use_beta_colors else "black",
            )

    # ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_ylim(ymin, ymax)

    # Ticks : tous les multiples de TICK_VAL (gauche + droite), sans minor ticks
    k_min = int(np.ceil(ymin / TICK_VAL - 1e-12))
    k_max = int(np.floor(ymax / TICK_VAL + 1e-12))
    all_positions = [k * TICK_VAL for k in range(k_min, k_max + 1)]

    # Labels : 0 sur chaque axe + les 4 ticks les plus proches de chaque 0
    labels_by_k = {}
    for off in offsets:
        k0 = int(round(off / TICK_VAL))
        labels_by_k[k0] = "0"
        for d in GRAD_OFFSETS:
            kd = k0 + d
            if k_min <= kd <= k_max and kd not in labels_by_k:
                val = d * TICK_VAL
                txt = f"{val:g}"
                labels_by_k[kd] = rf"${txt}$" if USE_TEX else txt

    all_labels = [labels_by_k.get(k, "") for k in range(k_min, k_max + 1)]

    ax.set_yticks(all_positions)
    ax.set_yticklabels(all_labels, fontsize=6.5)

    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(
        axis="y", which="major",
        length=5, left=True, right=True, labelleft=True, labelright=False,
    )
    ax.tick_params(
        axis="y", which="minor",
        length=0, left=False, right=False, labelleft=False, labelright=False,
    )

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    # add_alpha_c_axis(ax)

    ordered_beta_handles = list(reversed(beta_handles))
    all_handles = list(handles or []) + ordered_beta_handles
    if beta_in_legend and all_handles:
        ax.legend(handles=all_handles, loc="best", fontsize=6)

    plt.tight_layout(pad=0.3)
    save_fig(fig, stem, output_dir)
    plt.close(fig)


def stacked_rho(data, N, output_dir):

    betas = sorted({float(b) for df in data.values()
                    for b, n in zip(df["beta"], df["N"]) if int(n) == N})
    if not betas:
        return

    def curves_of(beta):
        out = []
        for method, df in data.items():
            d = df[np.isclose(df["beta"], beta) & (df["N"] == N)].sort_values("alpha")
            if d.empty:
                continue
            _, c, mk = STYLE[method]
            out.append(dict(alpha=d["alpha"].to_numpy(float),
                            y=d[f"rho_{OBS}"].to_numpy(float),
                            lo=d[f"rho_{OBS}_lo"].to_numpy(float),
                            hi=d[f"rho_{OBS}_hi"].to_numpy(float),
                            color=c, marker=mk))
        return out

    handles = [Line2D([], [], color=STYLE[m][1], marker=STYLE[m][2], ls="-",
                      fillstyle="none", ms=MS, label=STYLE[m][0])
               for m in STYLE if m in data]

    stacked_figure(N, betas, curves_of, r"$\rho$ (décalé par $\beta$)",
                   f"rho_{OBS}_stacked_N{N}", handles, output_dir)

# ============================================================
# 3 SUBPLOTS ACCOLES : un panneau par beta, même N
# ============================================================

def make_vert3_figure(data, betas, N, output_dir):
    betas = sorted(betas)[:3]
    if len(betas) < 3:
        return

    fig, axes = plt.subplots(
        3, 1, figsize=(3.6, 6.2), sharex=True,
        gridspec_kw={"hspace": 0.0}
    )

    any_ok = False
    for i, (ax, beta) in enumerate(zip(axes, betas)):
        handles = []
        for method, df in data.items():
            d = df[np.isclose(df["beta"], beta) & (df["N"] == N)].sort_values("alpha")
            if d.empty:
                continue
            label, c, mk = STYLE[method]
            draw_curve(
                ax,
                d["alpha"].to_numpy(float),
                d[f"rho_{OBS}"].to_numpy(float),
                d[f"rho_{OBS}_lo"].to_numpy(float),
                d[f"rho_{OBS}_hi"].to_numpy(float),
                c, mk,
            )
            handles.append(Line2D([], [], color=c, marker=mk, ls="-",
                                  fillstyle="none", ms=MS, label=label))
        if not handles:
            continue
        any_ok = True

        ax.axhline(0.0, color="#444444", lw=0.6, ls=":", zorder=0)
        ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)
        ax.set_ylabel(r"$\rho$")
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))

        if i == 0:
            #add_alpha_c_axis(ax)
            ax.legend(handles=handles, loc="best", fontsize=6)
        else:
            ax.tick_params(axis="x", which="both", top=False)

        ax.text(
            1.02, 0.5, rf"$\beta={beta:g}$",
            transform=ax.transAxes, va="center", ha="left", fontsize=7.5
        )

        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)

    if not any_ok:
        plt.close(fig)
        return

    axes[-1].set_xlabel(r"$\alpha$")
    plt.tight_layout(pad=0.25)
    save_fig(fig, f"rho_{OBS}_vs_alpha_vert3_N{N}", output_dir)
    plt.close(fig)


def _plot_ftest_on_ax(ax, tab, beta, N, show_ylabel=True, show_legend=False):
    d = tab[np.isclose(tab["beta"], beta) & (tab["N"] == N)].sort_values("alpha")
    if d.empty:
        return False

    _, c, mk = STYLE["bits"]
    alpha = d["alpha"].to_numpy(float)
    rho = d["rho_F"].to_numpy(float)
    lo = d["rho_F_lo"].to_numpy(float)
    hi = d["rho_F_hi"].to_numpy(float)
    sig = d["p"].to_numpy(float) < ALPHA_TEST

    draw_curve(ax, alpha, rho, lo, hi, c, mk, filled=sig)
    ax.axhline(0.0, color="#444444", lw=0.6, ls=":", zorder=0)
    ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(r"$\alpha$")
    if show_ylabel:
        ax.set_ylabel(r"$\hat\rho_F = (V_{\mathrm{bits}}/V_{\mathrm{ref}} - 1)/%d$" % (N_REP - 1))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    #add_alpha_c_axis(ax)
    ax.set_title(rf"$\beta = {beta:g}$", fontsize=7, pad=3)

    if show_legend:
        handles = [
            Line2D([], [], color=c, marker=mk, ls="none", ms=MS,
                   label=rf"$p < {ALPHA_TEST:g}$"),
            Line2D([], [], color=c, marker=mk, ls="none", fillstyle="none", ms=MS,
                   markeredgewidth=1.0, label="n.s."),
        ]
        ax.legend(handles=handles, loc="best", fontsize=6)
    return True


def make_ftest_vert3_figure(tab, betas, N, output_dir):
    betas = sorted(betas)[:3]
    if len(betas) < 3:
        return

    fig, axes = plt.subplots(
        3, 1, figsize=(3.6, 6.2), sharex=True, sharey=False,
        gridspec_kw={"hspace": 0.0}
    )

    any_ok = False
    for i, (ax, beta) in enumerate(zip(axes, betas)):
        ok = _plot_ftest_on_ax(
            ax, tab, beta, N,
            show_ylabel=True,
            show_legend=(i == 0),
        )
        any_ok = any_ok or ok

        if i < 2:
            ax.tick_params(axis="x", which="both", labelbottom=False, top=False)
        #else:
            #add_alpha_c_axis(ax)  # ou sur axes[0] selon où tu veux α_c

        ax.text(
            1.02, 0.5, rf"$\beta={beta:g}$",
            transform=ax.transAxes, va="center", ha="left", fontsize=7.5
        )

    if not any_ok:
        plt.close(fig)
        return

    axes[-1].set_xlabel(r"$\alpha$")
    fig.suptitle(rf"$N = {N}$", fontsize=8, y=1.01)
    plt.tight_layout(pad=0.25)
    save_fig(fig, f"ftest_{OBS}_vs_alpha_vert3_N{N}", output_dir)
    plt.close(fig)
    
def stacked_ftest(tab, N, output_dir):

    betas = sorted(float(b) for b in tab.loc[tab["N"] == N, "beta"].unique())
    if not betas:
        return

    _, c, mk = STYLE["bits"]

    color_F_test ="#1C1818FF"

    def curves_of(beta):
        d = tab[np.isclose(tab["beta"], beta) & (tab["N"] == N)].sort_values("alpha")
        if d.empty:
            return []
        return [dict(alpha=d["alpha"].to_numpy(float),
                     y=d["rho_F"].to_numpy(float),
                     lo=d["rho_F_lo"].to_numpy(float),
                     hi=d["rho_F_hi"].to_numpy(float),
                     color=color_F_test, marker=mk,
                     filled=(d["p"].to_numpy(float) < ALPHA_TEST))]

    handles = [
        Line2D([], [], color=color_F_test, marker=mk, ls="none", ms=MS,
               label=rf"$p < {ALPHA_TEST:g}$"),
        Line2D([], [], color=color_F_test, marker=mk, ls="none", fillstyle="none", ms=MS,
               markeredgewidth=1.0, label="n.s."),
    ]
    stacked_figure(
        N, betas, curves_of,
        r"$\hat\rho_F$ (décalé par $\beta$)",
        f"ftest_{OBS}_stacked_N{N}", handles, output_dir,
        GAP_TICKS=GAP_TICKS_F,
        PAD_TOP_TICKS= PAD_TOP_TICKS_F,
        use_beta_colors=True,
        beta_in_legend=True,
    )


BETA_MARKERS = {
    1:  "o",
    4:  "s",
    20: "^",
}

def make_ftest_overlay_figure(tab, betas, N, output_dir):
    betas = sorted(betas)[:3]
    if not betas:
        return

    fig, ax = plt.subplots(figsize=(3.6, 2.8))

    fallback_colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    fallback_markers = ["o", "s", "^", "D"]
    color_handles = []

    any_ok = False
    for idx, beta in enumerate(betas):
        d = tab[np.isclose(tab["beta"], beta) & (tab["N"] == N)].sort_values("alpha")
        if d.empty:
            continue
        any_ok = True

        b_key = int(beta) if float(beta).is_integer() else beta
        c = BETA_COLORS.get(b_key, fallback_colors[idx % len(fallback_colors)])
        mk = BETA_MARKERS.get(b_key, fallback_markers[idx % len(fallback_markers)])

        alpha = d["alpha"].to_numpy(float)
        rho = d["rho_F"].to_numpy(float)
        lo = d["rho_F_lo"].to_numpy(float)
        hi = d["rho_F_hi"].to_numpy(float)
        sig = d["p"].to_numpy(float) < ALPHA_TEST

        draw_curve(ax, alpha, rho, lo, hi, c, mk, filled=sig, zorder=4 + idx)
        color_handles.append(
            Line2D([], [], color=c, marker=mk, ls="-", ms=MS,
                   markerfacecolor="none", markeredgewidth=1.0,
                   label=rf"$\beta = {beta:g}$")
        )

    if not any_ok:
        plt.close(fig)
        return

    ax.axhline(0.0, color="#444444", lw=0.6, ls=":", zorder=0)
    #ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\hat\rho_F = (V_{\mathrm{bits}}/V_{\mathrm{ref}} - 1)/%d$" % (N_REP - 1))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    #add_alpha_c_axis(ax)

    sig_handles = [
        Line2D([], [], color="#444444", marker="o", ls="none", ms=MS,
               label=rf"$p < {ALPHA_TEST:g}$"),
        Line2D([], [], color="#444444", marker="o", ls="none", fillstyle="none", ms=MS,
               markeredgewidth=1.0, label="n.s."),
    ]
    ax.legend(handles=color_handles + sig_handles, loc="best",
              fontsize=6, title=rf"$N = {N}$", title_fontsize=6)

    plt.tight_layout(pad=0.3)
    save_fig(fig, f"ftest_{OBS}_vs_alpha_overlay_N{N}", output_dir)
    plt.close(fig)


# ============================================================
# TEST F : V_bits / V_ref
# ============================================================

def runs_column(df):
    for c in RUNS_COLS:
        if c in df.columns:
            return c
    return None


def f_test_table(data):
    """F = V_bits / V_ref ~ F(R_b - 1, R_r - 1) sous H0 (rho = 0).

    rho_F = (F - 1) / (N_REP - 1)      [E(F) = 1 + (N_REP - 1) rho]
    p     : unilatéral (H1 : rho > 0)
    IC    : bilatéral à (1 - ALPHA_TEST), propagé de F vers rho_F
    """
    if "bits" not in data or "nobits" not in data:
        print("[F-test] il faut les deux modèles (bits et nobits) : ignoré")
        return None

    vcol = f"V_{OBS}"

    def prep(df, tag):
        d = df[KEYS + [vcol]].copy()
        for k in KEYS:
            d[k] = d[k].astype(float).round(9)
        d = d.rename(columns={vcol: f"V_{tag}"})
        rc = runs_column(df)
        if rc is None:
            print(f"[F-test] pas de colonne R pour '{tag}', R = {R_RUNS} supposé")
            d[f"R_{tag}"] = float(R_RUNS)
        else:
            d[f"R_{tag}"] = df[rc].to_numpy(float)
        return d

    t = prep(data["bits"], "b").merge(prep(data["nobits"], "r"), on=KEYS)
    if t.empty:
        print("[F-test] aucun (beta, N, alpha) commun aux deux modèles")
        return None

    d1 = (t["R_b"] - 1).to_numpy(float)
    d2 = (t["R_r"] - 1).to_numpy(float)

    F = (t["V_b"] / t["V_r"]).to_numpy(float)
    t["F"] = F
    t["p"] = stats.f.sf(F, d1, d2)

    # IC du rapport des variances vraies : [F / F_{1-a/2}(d1,d2), F * F_{1-a/2}(d2,d1)]
    t["F_lo"] = F / stats.f.ppf(1 - ALPHA_TEST / 2, d1, d2)
    t["F_hi"] = F * stats.f.ppf(1 - ALPHA_TEST / 2, d2, d1)

    for col in ("F", "F_lo", "F_hi"):
        t["rho_" + col] = (t[col] - 1.0) / (N_REP - 1)
    t["n_eff"] = N_REP / t["F"]

    return t.sort_values(KEYS).reset_index(drop=True)


def make_ftest_figure(tab, beta, N, output_dir):

    d = tab[np.isclose(tab["beta"], beta) & (tab["N"] == N)].sort_values("alpha")
    if d.empty:
        return

    _, c, mk = STYLE["bits"]

    alpha = d["alpha"].to_numpy(float)
    rho = d["rho_F"].to_numpy(float)
    lo = d["rho_F_lo"].to_numpy(float)
    hi = d["rho_F_hi"].to_numpy(float)
    sig = d["p"].to_numpy(float) < ALPHA_TEST

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    draw_curve(ax, alpha, rho, lo, hi, c, mk, filled=sig)

    ax.axhline(0.0, color="#444444", lw=0.6, ls=":", zorder=0)
    #ax.axvline(ALPHA_C, color="0.4", lw=0.8, ls="--", zorder=0)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\hat\rho_F = (V_{\mathrm{bits}}/V_{\mathrm{ref}} - 1)/%d$" % (N_REP - 1))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    #add_alpha_c_axis(ax)

    handles = [
        Line2D([], [], color=c, marker=mk, ls="none", ms=MS,
               label=rf"$p < {ALPHA_TEST:g}$"),
        Line2D([], [], color=c, marker=mk, ls="none", fillstyle="none", ms=MS,
               markeredgewidth=1.0, label="n.s."),
    ]
    ax.legend(handles=handles, loc="best", fontsize=6,
              title=rf"$\beta = {beta:g}$, $N = {N}$", title_fontsize=6)

    plt.tight_layout(pad=0.3)
    save_fig(fig, f"ftest_{OBS}_vs_alpha_beta{beta:g}_N{N}", output_dir)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    data = load_data()

    pairs = sorted({(float(b), int(n))
                    for df in data.values()
                    for b, n in zip(df["beta"], df["N"])})

    if not pairs:
        raise ValueError("No data to plot")

    Ns = sorted({n for _, n in pairs})

    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    if PLOT_SINGLE:
        for beta, N in pairs:
            print(f"[INFO] beta = {beta:g} | N = {N}")
            make_figure(data, beta, N, output_dir)

    if PLOT_STACKED:
        for N in Ns:
            print(f"[INFO] figure empilée rho | N = {N}")
            stacked_rho(data, N, output_dir)

    if PLOT_GRID_3:
        for N in Ns:
            betas_N = sorted({float(b) for df in data.values()
                              for b, n in zip(df["beta"], df["N"]) if int(n) == N})
            make_vert3_figure(data, betas_N, N, output_dir)

    # ---------------- test F, à la suite des plots ----------------
    if F_TEST:
        tab = f_test_table(data)
        if tab is not None:
            csv_path = ROOT / f"f_test_{OBS}.csv"
            tab.to_csv(csv_path, index=False, float_format="%.6g")
            print(f"[F-test] table -> {csv_path}")

            for (beta, N), g in tab.groupby(["beta", "N"]):
                n_sig = int((g["p"] < ALPHA_TEST).sum())
                print(f"[F-test] beta = {beta:g} | N = {int(N)} : "
                      f"{n_sig}/{len(g)} alpha avec p < {ALPHA_TEST:g}, "
                      f"max rho_F = {g['rho_F'].max():.4f}, "
                      f"min n_eff = {g['n_eff'].min():.1f}")

            if PLOT_SINGLE:
                for beta, N in pairs:
                    make_ftest_figure(tab, beta, N, output_dir)

            if PLOT_STACKED:
                for N in Ns:
                    print(f"[INFO] figure empilée test F | N = {N}")
                    stacked_ftest(tab, N, output_dir)

            if PLOT_GRID_3:
                for N in Ns:
                    betas_N = sorted(float(b) for b in tab.loc[tab["N"] == N, "beta"].unique())
                    make_ftest_vert3_figure(tab, betas_N, N, output_dir)

            for N in Ns:
                betas_N = sorted(float(b) for b in tab.loc[tab["N"] == N, "beta"].unique())
                make_ftest_overlay_figure(tab, betas_N, N, output_dir)       

    print(f"Saved figures to: {output_dir.resolve()}")