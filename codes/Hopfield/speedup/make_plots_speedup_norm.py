#!/usr/bin/env python3
"""
Figures and summary table from TIMES PER SWEEP: (t_total - t_init) / n_sweeps.

Reuses the plotting functions of make_plots_speedup.py (keep both files side by side).

python make_plots_norm.py speedup.csv speedup_fine.csv -i init_times.csv -o results
"""
import argparse
import io
import os

import numpy as np
import pandas as pd

import make_plots_speedup as mp

PARAMS = ["N", "rho", "alpha", "P", "beta", "k_eff"]
ALGOS = ("neighbors", "overlaps")


def read_csv_safe(path):
    """Ignore a last line still being written by the job."""
    with open(path) as f:
        text = f.read()
    return pd.read_csv(io.StringIO(text[:text.rfind("\n") + 1]))


def cols(m):
    ov, ne = mp.time_cols(m)
    return {"neighbors": ne, "overlaps": ov}


def load(paths, init_path):
    tcols = [c for m in mp.METHODS for c in mp.time_cols(m)]
    init = read_csv_safe(init_path)
    frames = []

    for path in paths:
        raw = read_csv_safe(path)
        for c in ("rho", "alpha", "beta"):
            raw[c] = raw[c].astype(float).round(6)

        net = mp.subtract_init_times(raw, init.assign(rho=init.rho.round(6), alpha=init.alpha.round(6)), tcols)

        for c in tcols:
            # Measured, but shorter than its init: cannot be compared.
            net[f"bad_{c}"] = raw[c].notna().to_numpy() & net[c].isna().to_numpy()
            net[c] = net[c] / net["n_sweeps"]

        net["source"] = os.path.basename(path)
        frames.append(net)

    full = pd.concat(frames, ignore_index=True)

    # One row per cell: median over files / recomputed lines.
    g = full.groupby(PARAMS, as_index=False, sort=True)
    out = g[tcols].median()

    # Common number of sweeps for all timing measurements.
    out["N_sweeps"] = full.groupby(PARAMS, sort=True)["n_sweeps"].median().to_numpy()

    bad = g[[f"bad_{c}" for c in tcols]].max()
    out["n_rows"] = g.size()["size"]
    out["sources"] = g["source"].agg(lambda s: "+".join(sorted(set(s))))["source"]

    return out, bad


def decide(df, bad):
    """Select the fastest valid algorithm for each method."""
    for m in mp.METHODS:
        c = cols(m)
        ne, ov = df[c["neighbors"]], df[c["overlaps"]]

        invalid = (bad[f"bad_{c['neighbors']}"] & ne.isna()) | (bad[f"bad_{c['overlaps']}"] & ov.isna())
        ok = (ne.notna() | ov.notna()) & ~invalid
        ov_wins = ov.notna() & (ne.isna() | (ov < ne))

        prefix = "bitwise" if m == "bitwise" else f"classic_{m}"
        df[f"method_{prefix}"] = np.where(ok, np.where(ov_wins, "overlaps", "neighbors"), "")
        df[f"t_{prefix}"] = np.fmin(ne, ov).where(ok)

    tb = df[[f"t_{'bitwise' if m == 'bitwise' else f'classic_{m}'}" for m in mp.METHODS]]
    full = tb.notna().all(axis=1)

    df["best_method"] = ""
    df.loc[full, "best_method"] = tb[full].idxmin(axis=1).str.replace("t_", "")

    for k in mp.KINDS:
        prefix = f"classic_{k}"
        sp = df[f"t_{prefix}"] / df["t_bitwise"]
        df[f"speedup_{k}"] = sp.where(np.isfinite(sp) & (sp > 0))

    return df

def write_summary(df, path):
    order = PARAMS + ["N_sweeps"]

    for m in mp.METHODS:
        prefix = "bitwise" if m == "bitwise" else f"classic_{m}"
        order += [f"method_{prefix}", f"t_{prefix}"]

    order += ["best_method", "speedup_indep", "speedup_shared", "n_rows", "sources"]
    df[order].to_csv(path, index=False)
    print(f"  -> {path} ({len(df)} cells)")

def figures(df, root):

    if "bitwise_neighbors_used" not in df.columns:
        t_ov, t_ne = mp.time_cols("bitwise")
        ov = df[t_ov].to_numpy(dtype=float)
        ne = df[t_ne].to_numpy(dtype=float)
        ov_ok, ne_ok = np.isfinite(ov), np.isfinite(ne)
        df = df.copy()
        df["bitwise_neighbors_used"] = ne_ok & (~ov_ok | (ne <= ov))

    outdirs = {k: os.path.join(root, "figures", k) for k in mp.METHODS}
    best = {m: os.path.join(root, "figures", "best_method", m) for m in mp.METHODS}

    for d in (*outdirs.values(), *best.values()):
        os.makedirs(d, exist_ok=True)

    # Best algorithm grids (undecided cells left blank).
    N = df.N.max()

    for beta in sorted(df.loc[df.N == N, "beta"].unique()):
        sub = df[(df.N == N) & (df.beta == beta) & df.rho.between(0.5, 1.0)]

        for m in mp.METHODS:
            s = sub.copy()
            prefix = "bitwise" if m == "bitwise" else f"classic_{m}"
            s.loc[s[f"method_{prefix}"] == "", list(mp.time_cols(m))] = np.nan

            if len(s):
                mp.symbol_map(s, "rho", "alpha", m, f"best_algo_{m}_alpha_rho_{mp.tag(N=N, beta=beta)}", best[m])

    def pick(specs):
        try:
            return mp.drill(df, specs)
        except ValueError as e:
            print(f"  [skip] {e}")
            return None, None

    lab = {k: rf"Speed-up vs classic {k}" for k in mp.KINDS}
    alphas = [0.05, 0.1, 0.2, 0.4, 0.8]

    v, s = pick([("N", "max"), ("rho", 1.0), ("alpha", 0.1)])
    if v:
        for k in mp.KINDS:
            mp.line_curves([("", s)], "beta", f"speedup_{k}", f"speedup_vs_beta_{k}_{mp.tag(**v)}", lab[k], outdirs[k])

    for fixed, gcol, xcol, stem in (
        ([("N", "max"), ("rho", 0.5)], "alpha", "beta", "speedup_vs_beta_alphas"),
        ([("N", "max"), ("beta", 1.0)], "alpha", "rho", "speedup_vs_rho_alphas"),
        ([("rho", 0.5), ("alpha", 0.1)], "N", "beta", "speedup_vs_beta_N"),
    ):
        v, s = pick(fixed)
        if v:
            groups = mp.param_groups(s, gcol, alphas if gcol == "alpha" else None)
            for k in mp.KINDS:
                mp.line_curves(groups, xcol, f"speedup_{k}", f"{stem}_{k}_{mp.tag(**v)}", lab[k], outdirs[k], "viridis")

    for fixed, x, y, stem in (
        ([("N", "max"), ("beta", 1.0)], "rho", "alpha", "alpha_rho"),
        ([("alpha", 0.1), ("beta", 1.0)], "rho", "N", "N_rho"),
    ):
        v, s = pick(fixed)
        if v:
            for k in mp.KINDS:
                mp.heatmap(s, x, y, f"speedup_{k}", f"speedup_{k}_{stem}_{mp.tag(**v)}", lab[k], outdirs[k])

    v, s = pick([("N", "max"), ("alpha", 0.05), ("beta", 1.0)])
    if v:
        for m in mp.METHODS:
            mp.nonneighbor_plot(s, m, v["N"], v["alpha"], v["beta"], f"time_{m}_vs_nonneighbors_{mp.tag(**v)}", outdirs[m])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+", help="one or more speedup CSV files")
    p.add_argument("-i", "--init", default="init_times.csv")
    p.add_argument("-o", "--out", help="default: folder of the first CSV")
    p.add_argument("--png", action="store_true")
    p.add_argument("--no-tex", action="store_true")
    p.add_argument("--table-only", action="store_true")

    a = p.parse_args()
    a.out = a.out or os.path.dirname(os.path.abspath(a.csv[0]))

    os.makedirs(a.out, exist_ok=True)
    df, bad = load(a.csv, a.init)
    df = decide(df, bad)
    write_summary(df, os.path.join(a.out, "summary.csv"))

    if not a.table_only:
        mp.WRITE_PNG, mp.OVERWRITE, mp.TIME_UNIT = a.png, True, "s"
        mp.set_style(not a.no_tex)
        figures(df, a.out)


if __name__ == "__main__":
    main()