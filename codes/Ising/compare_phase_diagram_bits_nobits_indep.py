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

ROOT = Path("../../results/Ising/indep")

N_SELECTION = 100  # None -> first N found

Tc = 2.0 / np.log(1.0 + np.sqrt(2.0))


# ============================================================
# DATA
# ============================================================

def moments_file(method):
    return ROOT / method / "moments" / "rho_vs_T.csv"


def load_data(method, N):

    f = moments_file(method)

    if not f.exists():
        raise FileNotFoundError(f"Missing file: {f}")

    df = pd.read_csv(f)

    df = df[df["N"] == N].copy()
    df = df.sort_values("T")

    T = df["T"].to_numpy(dtype=float)
    m2 = df["mean_m2"].to_numpy(dtype=float)
    err_m2 = df["err_m2"].to_numpy(dtype=float)

    # Propagation of uncertainty:
    # sqrt(<m^2>) -> sigma = err_m2 / (2 sqrt(<m^2>))

    y = np.sqrt(np.clip(m2, 0, None))

    err = np.zeros_like(y)
    mask = y > 0
    err[mask] = err_m2[mask] / (2 * y[mask])

    return T, y, err


def pick_N():

    if N_SELECTION is not None:
        return N_SELECTION

    f = moments_file("bits")

    if not f.exists():
        raise FileNotFoundError(f"Missing file: {f}")

    df = pd.read_csv(f)

    Ns = np.sort(df["N"].unique())

    if len(Ns) == 0:
        raise ValueError("No N values found")

    return int(Ns[0])


def onsager(T):

    arg = 1 - np.sinh(2 / T) ** (-4)

    return np.where(
        arg > 0,
        np.clip(arg, 0, None) ** (1 / 8),
        0.0
    )


# ============================================================
# PLOT
# ============================================================

def make_figure(data, N, output_dir):

    # ========================================================
    # FIGURE 1: PHASE DIAGRAM
    # ========================================================

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    T_th = np.linspace(0.5, 3.5, 1000)

    ax.plot(
        T_th, onsager(T_th),
        color="0.3", lw=1.0, zorder=1
    )

    for key in ("bits", "nobits"):

        T, y, e = data[key]
        _, c, mk = STYLE[key]

        ax.plot(T, y, color=c, lw=1.2, zorder=2)

        ax.plot(
            T, y,
            linestyle="none",
            marker=mk,
            color=c,
            markersize=MS,
            markerfacecolor="none",
            markeredgewidth=1.0,
            zorder=4
        )

    ax.axvline(Tc, color="0.4", lw=0.8, ls="--", zorder=0)

    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$\sqrt{\langle m^2\rangle}$")

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.9, 3.1)

    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    # Top axis: Tc
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    top.set_xticks([Tc])
    top.set_xticklabels([r"$T_c$"], fontsize=8)
    top.tick_params(direction="in", length=5, width=0.8)
    top.xaxis.set_minor_locator(ticker.NullLocator())

    handles = [
        Line2D(
            [], [],
            color=STYLE[k][1],
            marker=STYLE[k][2],
            ls="-",
            fillstyle="none",
            ms=MS,
            label=STYLE[k][0]
        )
        for k in ("bits", "nobits")
    ]

    handles.append(
        Line2D([], [], color="0.3", lw=1.0, label="Onsager")
    )

    ax.legend(handles=handles, loc="best", fontsize=7)

    plt.tight_layout(pad=0.3)

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"phase_diagram_N{N}.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

    # ========================================================
    # FIGURE 2: DIFFERENCE
    # ========================================================

    Tb, yb, eb = data["bits"]
    Ti, yi, ei = data["nobits"]

    common, ib, ii = np.intersect1d(
        np.round(Tb, 5),
        np.round(Ti, 5),
        return_indices=True
    )

    diff = yb[ib] - yi[ii]

    sigma_bits = eb[ib]
    sigma_indep = ei[ii]

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    # Difference
    ax.plot(
        common, diff,
        color="0.15",
        marker="o",
        markersize=MS,
        markerfacecolor="none",
        lw=1.2,
        label=r"$m_{\mathrm{bits}}-m_{\mathrm{indep}}$",
        zorder=3
    )

    # Individual uncertainty contributions
    ax.fill_between(
        common,
        -sigma_bits,
        sigma_bits,
        color=STYLE["bits"][1],
        alpha=0.20,
        lw=0,
        label=r"$\pm\sigma_{\mathrm{bits}}$",
        zorder=1
    )

    ax.fill_between(
        common,
        -sigma_indep,
        sigma_indep,
        color=STYLE["nobits"][1],
        alpha=0.20,
        lw=0,
        label=r"$\pm\sigma_{\mathrm{indep}}$",
        zorder=2
    )

    ax.axhline(0, color="0.3", lw=0.8, ls="--")

    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(
        r"$\sqrt{\langle m^2\rangle}_{\mathrm{bits}}"
        r"-\sqrt{\langle m^2\rangle}_{\mathrm{indep}}$"
    )

    ax.set_xlim(0.9, 3.1)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    ax.legend(loc="best", fontsize=7)

    plt.tight_layout(pad=0.3)

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"difference_N{N}.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

    # Statistics
    if len(diff):
        print(
            f"  {len(common)} common T | "
            f"mean |diff| = {np.mean(np.abs(diff)):.3e} | "
            f"max |diff| = {np.max(np.abs(diff)):.3e}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    N = pick_N()

    print(f"[INFO] N = {N}")

    data = {}

    for method in ("bits", "nobits"):

        T, y, e = load_data(method, N)

        if len(T) == 0:
            raise ValueError(
                f"No data for {method} at N={N}"
            )

        data[method] = (T, y, e)

        print(
            f"[{method}] {len(T)} T | "
            f"mean err = {np.mean(e):.2e}"
        )

    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    make_figure(data, N, output_dir)

    print(f"Saved figures to: {output_dir.resolve()}")