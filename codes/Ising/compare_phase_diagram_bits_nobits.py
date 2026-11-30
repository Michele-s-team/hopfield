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
ROOT        = Path("../results/Ising")     # contient bits/ et nobits/
N_SELECTION = None                         # None -> premier N trouvé dans bits/
N_BLOCKS    = 10                           # blocs pour l'erreur temporelle
Tc          = 2.0 / np.log(1.0 + np.sqrt(2.0))


# ============================================================
# LECTURE
# ============================================================

def extract_N(name):
    m = re.search(r"N(\d+)", name)
    return int(m.group(1)) if m else None


def find_T_files(N_dir):
    """
    Renvoie [(T, fichier_csv)]. Gère deux organisations :
      N*/T_<T>.csv   (éventuellement dans N*/magnetization_matrix/)
      N*/T_<T>/<fichier>.csv
    """
    out = []
    for base in (N_dir / "magnetization_matrix", N_dir):
        for f in base.glob("T_*.csv"):
            m = re.search(r"T_([0-9.]+)\.csv$", f.name)
            if m:
                out.append((float(m.group(1)), f))
        if out:
            return sorted(out)
    for d in N_dir.glob("T_*"):
        if not d.is_dir():
            continue
        m = re.search(r"T_([0-9.]+)$", d.name)
        csvs = sorted(d.rglob("*.csv"))
        if m and csvs:
            out.append((float(m.group(1)), csvs[0]))
    return sorted(out)


def load_matrix(fpath):
    """(n_mesures, n_replicas) des aimantations enregistrées."""
    df = pd.read_csv(fpath)
    r_cols = [c for c in df.columns if re.fullmatch(r"r\d+", c)]
    return df[r_cols].to_numpy(dtype=float)


def time_mean_err(x, n_blocks=N_BLOCKS):
    """Moyenne temporelle par réplica + erreur par blocs (robuste à l'autocorrélation)."""
    n_t = x.shape[0]
    mean = x.mean(axis=0)
    nb = min(n_blocks, n_t)
    if nb < 2:
        return mean, np.zeros_like(mean)
    size = n_t // nb
    blocks = x[:nb * size].reshape(nb, size, -1).mean(axis=1)
    return mean, blocks.std(axis=0, ddof=1) / np.sqrt(nb)


def process_method(method, N):
    N_dir = ROOT / method / f"N{N}"
    Ts, y, err, err_t = [], [], [], []
    for T, f in find_T_files(N_dir):
        m = load_matrix(f)
        n_rep = m.shape[1]
        q_r, e_r = time_mean_err(m ** 2)
        Q = q_r.mean()
        e_time = np.sqrt(np.sum(e_r ** 2)) / n_rep
        e_rep  = q_r.std(ddof=1) / np.sqrt(n_rep)
        r = np.sqrt(Q)
        Ts.append(T)
        y.append(r)
        err.append(e_rep / (2 * r) if r > 0 else 0.0)
        err_t.append(e_time / (2 * r) if r > 0 else 0.0)
    order = np.argsort(Ts)
    return tuple(np.array(a)[order] for a in (Ts, y, err, err_t))


def pick_N():
    if N_SELECTION is not None:
        return N_SELECTION
    Ns = sorted(extract_N(d.name) for d in (ROOT / "bits").glob("N*") if d.is_dir())
    if not Ns:
        raise ValueError(f"No N* directories in {ROOT / 'bits'}")
    return Ns[0]


def onsager(T):
    arg = 1 - np.sinh(2 / T) ** (-4)
    return np.where(arg > 0, np.clip(arg, 0, None) ** (1 / 8), 0.0)


# ============================================================
# PLOT
# ============================================================

def make_figure(data, N, output_dir):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    T_th = np.linspace(0.5, 3.0, 1000)
    ax.plot(T_th, onsager(T_th), color="0.3", lw=1.0, zorder=1)

    for key in ("bits", "nobits"):
        T, y, e, _ = data[key]
        _, c, mk = STYLE[key]
        ax.plot(T, y, color=c, lw=1.2, zorder=2)
        ax.errorbar(T, y, yerr=e, fmt=mk, color=c, ms=MS, lw=0,
                    elinewidth=EW, capsize=CS, capthick=EW,
                    fillstyle="none", markeredgewidth=1.0, zorder=4)

    ax.axvline(Tc, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$\sqrt{\langle m^2\rangle}$")
    ax.set_ylim(-0.05, 1.05)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    # --- différence bitwise - indep (axe de droite) ---
    Tb, yb, eb, _ = data["bits"]
    Ti, yi, ei, _ = data["nobits"]
    common, ib, ii = np.intersect1d(np.round(Tb, 5), np.round(Ti, 5),
                                    return_indices=True)
    diff  = yb[ib] - yi[ii]
    ediff = np.sqrt(eb[ib] ** 2 + ei[ii] ** 2)

    ax2 = ax.twinx()
    ax2.plot(common, diff, color=DIFF_COLOR, lw=0.9, zorder=1)
    ax2.fill_between(common, diff - ediff, diff + ediff,
                     color=DIFF_COLOR, alpha=0.25, lw=0, zorder=0)
    ax2.axhline(0.0, color=DIFF_COLOR, lw=0.6, ls=":", zorder=0)
    ax2.set_ylabel(r"$\mathrm{bitwise}-\mathrm{indep.}$", color=DIFF_COLOR)
    ax2.tick_params(axis="y", colors=DIFF_COLOR, direction="in")
    ax2.yaxis.set_minor_locator(ticker.NullLocator())
    lim = max(1.2 * np.max(np.abs(diff) + ediff), 1e-3) if len(diff) else 0.05
    ax2.set_ylim(-lim, lim)

    # points principaux au-dessus de la bande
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
    handles.append(Patch(facecolor=DIFF_COLOR, alpha=0.25, edgecolor=DIFF_COLOR,
                         label=r"difference $\pm 1\sigma$"))
    ax.legend(handles=handles, loc="best", fontsize=6)

    plt.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"magnetization_bits_vs_indep_N{N}.{ext}",
                    bbox_inches="tight")
    plt.close(fig)

    if len(diff):
        z = diff / np.where(ediff > 0, ediff, np.nan)
        print(f"  mean |diff| = {np.mean(np.abs(diff)):.2e} | "
              f"mean uncertainty = {np.mean(ediff):.2e} | "
              f"mean |z| = {np.nanmean(np.abs(z)):.2f}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    N = pick_N()
    print(f"[INFO] N = {N}")

    data = {}
    for method in ("bits", "nobits"):
        T, y, e, e_t = process_method(method, N)
        if len(T) == 0:
            raise ValueError(f"No T data for {method} at N={N}")
        data[method] = (T, y, e, e_t)
        print(f"[{method}] {len(T)} T | mean err = {np.mean(e):.2e}"
              f" | mean temporal err = {np.mean(e_t):.2e}")

    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    make_figure(data, N, output_dir)
    print(f"Saved figures to: {output_dir.resolve()}")
