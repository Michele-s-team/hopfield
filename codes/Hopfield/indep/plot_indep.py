#!/usr/bin/env python3

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

mpl.rcParams.update({
    "text.usetex": True, "font.family": "serif",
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

mpl.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"

MS, EW, CS = 5.0, 0.6, 2

STYLE = {
    "bits":   ("bitwise",     "#1f77b4", "o"),
    "nobits": ("independent", "#d62728", "s"),
}

# ============================================================
# CONFIG
# ============================================================

ROOT = Path("../../../results/Hopfield/indep")

OBS = "am"                # "am" (m*) ou "m2"
BETA_SELECTION = None     # None -> tous les beta
N_SELECTION = None        # None -> tous les N

ALPHA_C = 0.138           # AGS, T = 0, N -> infini
V_MIN = 1e-20             # en dessous : aucune fluctuation, rho indéfini


# ============================================================
# DATA
# ============================================================

def summary_file(method):
    return ROOT / method / "moments" / "mstar_summary.csv"


def load_data():

    data = {}

    for method in STYLE:

        f = summary_file(method)

        if not f.exists():
            print(f"[WARN] Missing file: {f}")
            continue

        df = pd.read_csv(f)

        if BETA_SELECTION is not None:
            df = df[np.isclose(df["beta"], BETA_SELECTION)]
        if N_SELECTION is not None:
            df = df[df["N"] == N_SELECTION]

        undefined = df[f"V_{OBS}"] <= V_MIN
        if undefined.any():
            print(f"[{method}] {undefined.sum()} point(s) sans fluctuation, "
                  "non tracé(s)")

        data[method] = df[~undefined]

    if not data:
        raise FileNotFoundError("No summary file found")

    return data


# ============================================================
# PLOT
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
        yerr = np.nan_to_num(np.clip([rho - lo, hi - rho], 0, None))

        ax.plot(alpha, rho, color=c, lw=1.2, zorder=2)
        ax.errorbar(alpha, rho, yerr=yerr, fmt=mk, color=c, ms=MS, lw=0,
                    elinewidth=EW, capsize=CS, capthick=EW,
                    fillstyle="none", markeredgewidth=1.0, zorder=4)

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

    # --- axe du haut : alpha_c ---
    xlim = ax.get_xlim()
    if xlim[0] <= ALPHA_C <= xlim[1]:
        top = ax.twiny()
        top.set_xlim(xlim)
        top.set_xticks([ALPHA_C])
        top.set_xticklabels([r"$\alpha_c$"], fontsize=8)
        top.tick_params(direction="in", length=5, width=0.8)
        top.xaxis.set_minor_locator(ticker.NullLocator())

    ax.legend(handles=handles, loc="best", fontsize=6,
              title=rf"$\beta = {beta:g}$, $N = {N}$", title_fontsize=6)

    plt.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"rho_{OBS}_vs_alpha_beta{beta:g}_N{N}.{ext}",
                    bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    data = load_data()

    pairs = sorted({(float(b), int(n))
                    for df in data.values()
                    for b, n in zip(df["beta"], df["N"])})

    if not pairs:
        raise ValueError("No data to plot")

    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    for beta, N in pairs:
        print(f"[INFO] beta = {beta:g} | N = {N}")
        make_figure(data, beta, N, output_dir)

    print(f"Saved figures to: {output_dir.resolve()}")