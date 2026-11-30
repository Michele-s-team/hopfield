#!/usr/bin/env python3

import re
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker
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
    "axes.spines.top": True, "axes.spines.right": True,
    "legend.frameon": False, "legend.fontsize": 8,
    "legend.handlelength": 2.0, "legend.labelspacing": 0.3,
    "legend.handletextpad": 0.5,
    "font.size": 10, "axes.labelsize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 1.2,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})
mpl.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"

COLORS  = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#e07b00', '#8c564b', '#17becf']
MARKERS = ['o', 's', '^', 'D', 'v', 'p', '*']
MS, EW, CS = 5.0, 0.6, 2

# ============================================================
# CONFIG
# ============================================================
ROOT     = Path("../results/Ising/bits")          # contient N*/
Tc       = 2.0 / np.log(1.0 + np.sqrt(2.0))
N_BLOCKS = 10                                      # blocs pour l'erreur temporelle


# ============================================================
# UTIL / LECTURE
# ============================================================

def extract_N(name):
    m = re.search(r"N(\d+)", name)
    return int(m.group(1)) if m else None


def find_T_files(N_dir):
    for base in (N_dir / "magnetization_matrix", N_dir):
        files = sorted(base.glob("T_*.csv"))
        if files:
            return files
    return []


def load_matrix(fpath):
    """Matrice (n_mesures, n_replicas) des aimantations enregistrées."""
    df = pd.read_csv(fpath)
    r_cols = [c for c in df.columns if re.fullmatch(r"r\d+", c)]
    return df[r_cols].to_numpy(dtype=float)


def time_mean_err(x, n_blocks=N_BLOCKS):
    """
    x : (n_t, n_rep). Moyenne temporelle par réplica et son erreur.
    Erreur par blocs : robuste à l'autocorrélation tant que les blocs
    sont plus longs que le temps de corrélation.
    """
    n_t = x.shape[0]
    mean = x.mean(axis=0)
    nb = min(n_blocks, n_t)
    if nb < 2:
        return mean, np.zeros_like(mean)
    size = n_t // nb
    blocks = x[:nb * size].reshape(nb, size, -1).mean(axis=1)   # (nb, n_rep)
    err = blocks.std(axis=0, ddof=1) / np.sqrt(nb)
    return mean, err


def process_N(N_dir):
    """Renvoie T, sqrt(<m^2>), erreur (entre réplicas), erreur temporelle."""
    Ts, rms, err_rep, err_time = [], [], [], []
    for f in find_T_files(N_dir):
        mt = re.search(r"T_([0-9.]+)\.csv$", f.name)
        if not mt:
            continue
        m = load_matrix(f)                       # (n_t, n_rep)
        n_rep = m.shape[1]

        # 1) moyenne temporelle de m^2 par réplica + incertitude
        q_r, e_r = time_mean_err(m ** 2)

        # 2) moyenne sur les réplicas + incertitude entre réplicas
        Q = q_r.mean()
        e_rep = q_r.std(ddof=1) / np.sqrt(n_rep) if n_rep > 1 else 0.0
        e_t = np.sqrt(np.sum(e_r ** 2)) / n_rep  # propagation de l'erreur temporelle

        r = np.sqrt(Q)
        Ts.append(float(mt.group(1)))
        rms.append(r)
        err_rep.append(e_rep / (2 * r) if r > 0 else 0.0)
        err_time.append(e_t / (2 * r) if r > 0 else 0.0)

    order = np.argsort(Ts)
    return tuple(np.array(a)[order] for a in (Ts, rms, err_rep, err_time))


def onsager(T):
    arg = 1 - np.sinh(2 / T) ** (-4)
    return np.where(arg > 0, np.clip(arg, 0, None) ** (1 / 8), 0.0)


# ============================================================
# PLOT
# ============================================================

def plot_magnetization(results, output_dir):
    Ns = sorted(results)
    n = len(Ns)
    colors  = {N: COLORS[(n - 1 - i) % len(COLORS)]  for i, N in enumerate(Ns)}
    markers = {N: MARKERS[(n - 1 - i) % len(MARKERS)] for i, N in enumerate(Ns)}

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    T_th = np.linspace(0.5, 3.0, 1000)
    ax.plot(T_th, onsager(T_th), color="0.3", lw=1.0, zorder=1, label="Onsager")

    for N in Ns:
        T, y, e_rep, _ = results[N]
        ax.plot(T, y, color=colors[N], lw=1.2, zorder=2)
        ax.errorbar(T, y, yerr=e_rep, fmt=markers[N], color=colors[N],
                    ms=MS, lw=0, elinewidth=EW, capsize=CS, capthick=EW,
                    fillstyle="none", markeredgewidth=1.0, zorder=4,
                    label=fr"$N={N}$")

    ax.axvline(Tc, color="0.4", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$\sqrt{\langle m^2\rangle}$")
    ax.set_ylim(-0.05, 1.05)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    top.set_xticks([Tc])
    top.set_xticklabels([r"$T_c$"], fontsize=8)
    top.tick_params(direction="in", length=5, width=0.8)
    top.xaxis.set_minor_locator(ticker.NullLocator())

    ax.legend(loc="best", ncol=2, columnspacing=0.8, fontsize=6)

    plt.tight_layout(pad=0.3)
    fig.savefig(output_dir / "magnetization_vs_T_bits.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "magnetization_vs_T_bits.png", bbox_inches="tight")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    output_dir = ROOT / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for N_dir in sorted((d for d in ROOT.glob("N*") if d.is_dir()),
                        key=lambda p: extract_N(p.name)):
        N = extract_N(N_dir.name)
        print(f"[bits] N={N}")
        T, y, e_rep, e_t = process_N(N_dir)
        if len(T) == 0:
            print(f"  [SKIP] no T_*.csv in {N_dir}")
            continue
        results[N] = (T, y, e_rep, e_t)
        print(f"  {len(T)} T values | median err (replicas) = {np.median(e_rep):.2e}"
              f" | median err (time, propagated) = {np.median(e_t):.2e}")

    if not results:
        raise ValueError(f"No usable data in {ROOT}")

    plot_magnetization(results, output_dir)
    print(f"Saved figures to: {output_dir.resolve()}")
