#!/usr/bin/env python3

import re
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker
from matplotlib.ticker import AutoMinorLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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
DIFF_COLOR = "0.35"

# ============================================================
# CONFIG
# ============================================================
ROOT        = Path("../../results/Ising")   # contient bits/ et nobits/
MAG_DIR     = "moments"               # bits/moments/N<N>/T....csv
N_SELECTION = 128*128                         # None -> premier N trouvé dans bits/
Tc          = 2.0 / np.log(1.0 + np.sqrt(2.0))


# ============================================================
# LECTURE
# ============================================================


def moments_dir(method):
    return ROOT / method / "moments"

def extract_N(name):
    m = re.search(r"N(\d+)", name)
    return int(m.group(1)) if m else None


def mag_dir(method, N):
    return ROOT / method / MAG_DIR / f"N{N}"


def find_T_files(method, N):
    """Renvoie [(T, fichier)] triés par T. Accepte T_1.234.csv ou N25_T1.234.csv."""
    out = []
    for f in mag_dir(method, N).glob("*.csv"):
        m = re.search(r"T_?([0-9]+(?:\.[0-9]+)?)\.csv$", f.name)
        if m:
            out.append((float(m.group(1)), f))
    return sorted(out)


def process_method(method, N):
    """Renvoie T, sqrt(<m^2>), erreur (std entre réplicas / sqrt(n_rep), propagée)."""
    Ts, y, err = [], [], []
    for T, f in find_T_files(method, N):
        df = pd.read_csv(f)
        rep = df[df["r"].astype(str) != "mean"]
        m2 = rep["m2"].to_numpy(dtype=float)
        n_rep = len(m2)
        if n_rep < 2:
            print(f"  [SKIP] {f.name}: {n_rep} réplica(s)")
            continue
        Q = m2.mean()
        e_Q = m2.std(ddof=1) / np.sqrt(n_rep)
        r = np.sqrt(Q)
        Ts.append(T)
        y.append(r)
        err.append(e_Q / (2 * r) if r > 0 else 0.0)
    order = np.argsort(Ts)
    return tuple(np.array(a)[order] for a in (Ts, y, err))


def pick_N():
    if N_SELECTION is not None:
        return N_SELECTION
    d = ROOT / "bits" / MAG_DIR
    Ns = sorted(extract_N(p.name) for p in d.glob("N*") if p.is_dir())
    if not Ns:
        raise ValueError(f"No N* directories in {d}")
    return Ns[0]


def pick_N():
    if N_SELECTION is not None:
        return N_SELECTION
    d = moments_dir("bits")
    Ns = sorted(extract_N(p.name) for p in d.glob("N*") if p.is_dir())
    if not Ns:
        raise ValueError(f"No N* directories in {d}")
    return Ns[0]


def onsager(T):
    arg = 1 - np.sinh(2 / T) ** (-4)
    return np.where(arg > 0, np.clip(arg, 0, None) ** (1 / 8), 0.0)


# ============================================================
# PLOT
# ============================================================

def make_figure(data, N, output_dir):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    T_th = np.linspace(0.5, 3.5, 1000)
    ax.plot(T_th, onsager(T_th), color="0.3", lw=1.0, zorder=1)

    for key in ("bits", "nobits"):
        T, y, e = data[key]
        _, c, mk = STYLE[key]

        ax.plot(T, y, color=c, lw=1.2, zorder=2)

        # Only show error bars for independent replicas (NoBits).
        if key == "bits":
            ax.plot(T, y, linestyle="none", marker=mk, color=c,
                    markersize=MS, markerfacecolor="none",
                    markeredgewidth=1.0, zorder=4)

        elif key == "nobits":
            ax.errorbar(T, y, yerr=e, fmt=mk, color=c, ms=MS, lw=0,
                        elinewidth=EW, capsize=CS, capthick=EW,
                        fillstyle="none", markeredgewidth=1.0, zorder=4)

    ax.axvline(Tc, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$\sqrt{\langle m^2\rangle}$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.9, 3.1)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    # --- Difference bitwise - independent (right axis) ---
    Tb, yb, eb = data["bits"]
    Ti, yi, ei = data["nobits"]

    common, ib, ii = np.intersect1d(
        np.round(Tb, 5), np.round(Ti, 5),
        return_indices=True
    )

    diff  = yb[ib] - yi[ii]
    sigma = np.sqrt(eb[ib]**2 + ei[ii]**2)

    # différence exprimée en unités de sigma_delta (NaN si sigma = 0)
    z = np.where(sigma > 0, diff / np.where(sigma > 0, sigma, 1.0), np.nan)

    ax2 = ax.twinx()
    ax2.plot(common, z, color="k", lw=0.9, zorder=1)
    ax2.plot(common, z, linestyle="none", marker="d", color="k",
             markersize=MS * 0.8, markerfacecolor="none",
             markeredgewidth=0.9, zorder=2)

    ax2.fill_between(common, -1, 1,
                     color="0.6", alpha=0.25, lw=0, zorder=0)

    ax2.axhline(0.0, color="k", lw=0.6, ls=":", zorder=0)

    ax2.set_ylabel(r"$\Delta\sqrt{\langle m^2\rangle}/\sigma_{\Delta}$",
                   color="k")
    ax2.tick_params(axis="y", colors="k", direction="in")
    ax2.yaxis.set_minor_locator(ticker.NullLocator())

    zmax = np.nanmax(np.abs(z)) if np.any(np.isfinite(z)) else 3.0
    lim = max(1.2 * zmax, 3.0)          # au moins ±3 sigma visibles
    ax2.set_ylim(-lim, lim)

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    # --- axe du haut : Tc ---
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    top.set_xticks([Tc])
    top.set_xticklabels([r"$T_c$"], fontsize=8)
    top.tick_params(direction="in", length=5, width=0.8)
    top.xaxis.set_minor_locator(ticker.NullLocator())

    handles = [Line2D([], [], color=STYLE[k][1], marker=STYLE[k][2], ls="-",
                      fillstyle="none", ms=MS, label=STYLE[k][0])
               for k in ("bits", "nobits")]
    handles.append(Line2D([], [], color="0.3", lw=1.0, label="Onsager"))
    handles.append(Line2D([], [], color="k", marker="d", ls="-",
                          fillstyle="none", ms=MS * 0.8,
                          label=r"$\Delta\sqrt{\langle m^2\rangle}/\sigma_{\Delta}$"))
    handles.append(Patch(facecolor="0.6", alpha=0.25, edgecolor="0.6",
                         label=r"difference $\pm 1\sigma_{\Delta}$"))
    ax.legend(handles=handles, loc="best", fontsize=6)

    plt.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"magnetization_bits_vs_indep_N{N}.{ext}",
                    bbox_inches="tight")
    plt.close(fig)

    if len(diff):
        print(f"  {len(common)} T communs | mean |z| = {np.nanmean(np.abs(z)):.2f} "
              f"| max |z| = {np.nanmax(np.abs(z)):.2f}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    N = pick_N()
    print(f"[INFO] N = {N}")

    data = {}
    for method in ("bits", "nobits"):
        T, y, e = process_method(method, N)
        if len(T) == 0:
            raise ValueError(f"No data for {method} at N={N} in {mag_dir(method, N)}")
        data[method] = (T, y, e)
        print(f"[{method}] {len(T)} T | mean err = {np.mean(e):.2e}")

    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    make_figure(data, N, output_dir)
    print(f"Saved figures to: {output_dir.resolve()}")
