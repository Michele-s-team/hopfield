#!/usr/bin/env python3
'''
From the timing CSV file (C++ output, a single table containing the 6 methods):

1) reads the file(s) (multiple n_sweeps, multiple files: concatenated);
2) for each method (bits, nobits_indep, nobits_shared) for which the columns are
   present, adjusts t(S) = t0 + S*t1 per cell (N, rho, alpha, beta) and writes
       init_times_<kind>.csv: t0 as a function of (N, rho, alpha), averaged over beta;
3) for each pair (N, beta), adjusts the linear boundary between the two regimes
       c₁ * rho ≥ c₂ * alpha + c₃
   and writes boundary_<kind>.csv.

Convention: the region “c₁ rho ≥ c₂ alpha + c₃” is that where neighbours is slower
than overlaps (t1_nb ≥ t1_ov), i.e. where overlaps wins (large rho).
The boundary is defined to within a factor: we specify
   - c1 = 1 (so rho = c2*alpha + c3; diverges if the boundary is ~horizontal, alpha = const), e.g. rho = alpha + 1/2  ->  c2 = 1, c3 = 0.5
   - the normalised version c1² + c2² = 1 (columns *_unit), useful if the boundary
     is almost horizontal in the (rho, alpha) plane, c1 → 0.

Method: weighted logistic regression (weights |log(t1_nb/t1_ov)|, so cells
close to the ratio 1, which are noisy, carry little weight) with a small L2 regularisation.

Usage:
  python fit_boundary.py results/speedup.csv
  python fit_boundary.py a.csv b.csv c.csv --kinds bits --alpha-range 0.05 0.6 --rho-range 0.3 1
'''

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

KEY = ["N", "rho", "alpha", "beta"]
# kind -> prefixe des colonnes de temps (t_<prefixe>_{neighbors,overlaps}_<stat>)
KINDS = {
    "bits":          "t_bitwise",
    "nobits_indep":  "t_classic_indep",
    "nobits_shared": "t_classic_shared",
}


# ----------------------------------------------------------------------------- 1) lecture

def read_files(files):
    frames = []
    for p in files:
        try:
            d = pd.read_csv(p)
        except Exception as e:
            print(f"  [skip] {p}: illisible ({e})")
            continue
        miss = [c for c in KEY + ["n_sweeps"] if c not in d.columns]
        if miss:
            print(f"  [skip] {p}: colonnes manquantes {', '.join(miss)}")
            continue
        print(f"lu {p}: {len(d)} lignes, n_sweeps = "
              f"{', '.join(str(int(x)) for x in sorted(d['n_sweeps'].unique()))}")
        frames.append(d)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------- 2) fit t0, t1

def fit_cells(df, c_nb, c_ov, min_points):
    """t = t0 + S*t1 par cellule et par methode (poids 1/t : bruit relatif).

    t0 est estime pour chaque (N, rho, alpha, beta) puis moyenne sur beta ;
    t1 est ensuite re-ajuste a t0 fixe (forme fermee des moindres carres ponderes).
    """
    d = df[KEY + ["n_sweeps", c_nb, c_ov]].copy()
    for k in KEY:
        d[k] = d[k].astype(float).round(9)
    d = d.groupby(KEY + ["n_sweeps"], as_index=False)[[c_nb, c_ov]].median()
    cols = {"nb": c_nb, "ov": c_ov}

    rows = []
    for key, g in d.groupby(KEY):
        row = dict(zip(KEY, key))
        S = g["n_sweeps"].to_numpy(float)
        row["n_points"] = len(S)
        for tag, col in cols.items():
            t = g[col].to_numpy(float)
            t0 = np.nan
            if len(np.unique(S)) >= max(min_points, 2) and np.all(t > 0):
                _, t0 = np.polyfit(S, t, 1, w=1.0 / t)
            row[f"t0_raw_{tag}"] = t0
        rows.append(row)
    fits = pd.DataFrame(rows)

    for tag in cols:  # t0 moyenne sur beta
        fits[f"t0_{tag}"] = fits.groupby(["N", "rho", "alpha"])[f"t0_raw_{tag}"].transform("mean")

    idx = fits.set_index(KEY)
    for tag, col in cols.items():
        t1 = {}
        for key, g in d.groupby(KEY):
            S = g["n_sweeps"].to_numpy(float)
            t = g[col].to_numpy(float)
            t0 = idx.at[key, f"t0_{tag}"]
            ok = np.isfinite(t0) & (t > 0)
            t1[key] = (np.sum((t[ok] - t0) * S[ok] / t[ok] ** 2) / np.sum(S[ok] ** 2 / t[ok] ** 2)
                       if np.isfinite(t0) and ok.any() else np.nan)
        idx[f"t1_{tag}"] = pd.Series(t1)
    return idx.reset_index()


def init_table(fits):
    """t0 en fonction de (N, rho, alpha), moyenne sur beta."""
    g = fits.groupby(["N", "rho", "alpha"])
    out = g.agg(t0_nb=("t0_nb", "first"), t0_ov=("t0_ov", "first"),
                n_beta=("beta", "nunique")).reset_index()
    # t0_* est deja la moyenne sur beta (transform) : "first" la recupere
    return out.sort_values(["N", "alpha", "rho"])


# ----------------------------------------------------------------------------- 3) frontiere

def fit_line(rho, alpha, ratio_nb_ov, lam):
    """Cherche (a, b, c) tels que  a*rho - b*alpha - c >= 0  <=>  t1_nb >= t1_ov."""
    y = (ratio_nb_ov >= 1.0).astype(float)
    if y.min() == y.max():
        return None

    w = np.maximum(np.abs(np.log(ratio_nb_ov)), 1e-6)

    # Pondération équilibrée par classe (style sklearn "balanced")
    n_tot = len(y)
    n_pos = y.sum()          # overlaps wins (y == 1)
    n_neg = n_tot - n_pos    # neighbors wins (y == 0)
    class_w = np.where(y > 0, n_tot / (2.0 * n_pos), n_tot / (2.0 * n_neg))
    w = w * class_w
    sgn = 2.0 * y - 1.0

    def loss(p):
        s = p[0] * rho - p[1] * alpha - p[2]
        return np.sum(w * np.logaddexp(0.0, -sgn * s)) / w.sum() + lam * (p[0] ** 2 + p[1] ** 2)

    best = None
    for p0 in ([4, 4, 2], [4, 0, 2], [1, 1, 0.5]):
        r = minimize(loss, p0, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    a, b, c = best.x
    pred = (a * rho - b * alpha - c) >= 0
    acc = float(np.mean(pred == (y > 0)))
    acc_w = float(np.sum(w * (pred == (y > 0))) / w.sum())
    return a, b, c, acc, acc_w, int(y.sum()), int(len(y) - y.sum())


def boundary_table(fits, lam, min_cells):
    rows = []
    for (N, beta), g in fits.groupby(["N", "beta"]):
        g = g.dropna(subset=["t1_nb", "t1_ov"])
        g = g[(g["t1_nb"] > 0) & (g["t1_ov"] > 0)]
        row = dict(N=N, beta=beta, n_cells=len(g))
        keys = ["c1", "c2", "c3", "c1_unit", "c2_unit", "c3_unit",
                "acc", "acc_weighted", "n_overlaps_wins", "n_neighbors_wins"]
        row.update({k: np.nan for k in keys})
        if len(g) >= min_cells:
            npos = int((g["t1_nb"] >= g["t1_ov"]).sum())
            row.update(n_overlaps_wins=npos, n_neighbors_wins=len(g) - npos)
            res = fit_line(g["rho"].to_numpy(float), g["alpha"].to_numpy(float),
                           (g["t1_nb"] / g["t1_ov"]).to_numpy(float), lam)
            if res is None:
                print(f"  [skip] N={N:g} beta={beta:g}: un seul regime dans les donnees")
            else:
                a, b, c, acc, acc_w, npos, nneg = res
                n = np.hypot(a, b)
                if a > 1e-3:
                    row.update(c1=1.0, c2=b / a, c3=c / a)
                else:
                    print(f"  [warn] N={N:g} beta={beta:g}: c_1 <= 0 (frontiere ~ horizontale (alpha = const) ou inversee)")
                row.update(c1_unit=a / n, c2_unit=b / n, c3_unit=c / n, acc=acc,
                           acc_weighted=acc_w, n_overlaps_wins=npos, n_neighbors_wins=nneg)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main

def restrict(df, alpha_range, rho_range):
    for col, rng in (("alpha", alpha_range), ("rho", rho_range)):
        if rng:
            lo, hi = sorted(rng)
            df = df[(df[col] >= lo - 1e-9) & (df[col] <= hi + 1e-9)]
    return df


def process(kind, data, outdir_default, a):
    c_nb = f"{KINDS[kind]}_neighbors_{a.stat}"
    c_ov = f"{KINDS[kind]}_overlaps_{a.stat}"
    print(f"\n[{kind}]")
    miss = [c for c in (c_nb, c_ov) if c not in data.columns]
    if miss:
        print(f"  [skip] colonnes absentes : {', '.join(miss)}")
        return False
    df = data[KEY + ["n_sweeps", c_nb, c_ov]]
    if df["n_sweeps"].nunique() < max(a.min_points, 2):
        print(f"  [skip] il faut au moins {max(a.min_points, 2)} n_sweeps distincts")
        return False

    fits = fit_cells(df, c_nb, c_ov, a.min_points)
    outdir = a.outdir or outdir_default
    os.makedirs(outdir, exist_ok=True)

    p = os.path.join(outdir, f"init_times_{kind}.csv")
    init_table(fits).to_csv(p, index=False, float_format="%.6g")
    print(f"  -> {p}")

    fr = restrict(fits, a.alpha_range, a.rho_range)
    p = os.path.join(outdir, f"boundary_{kind}.csv")
    tab = boundary_table(fr, a.lam, a.min_cells)
    tab.to_csv(p, index=False, float_format="%.6g")
    print(f"  -> {p}")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="CSV de timings (un seul fichier, ou plusieurs a concatener)")
    ap.add_argument("--kinds", nargs="*", choices=list(KINDS), default=list(KINDS),
                    help="methodes a traiter (defaut : toutes celles presentes)")
    ap.add_argument("--outdir", default=None, help="defaut : dossier du premier CSV")
    ap.add_argument("--stat", default="median", choices=["median", "mean"])
    ap.add_argument("--min-points", type=int, default=3,
                    help="n_sweeps distincts minimum par cellule pour le fit t0/t1")
    ap.add_argument("--min-cells", type=int, default=6,
                    help="cellules minimum par (N, beta) pour ajuster la frontiere")
    ap.add_argument("--alpha-range", nargs=2, type=float, default=None)
    ap.add_argument("--rho-range", nargs=2, type=float, default=None)
    ap.add_argument("--lam", type=float, default=1e-3, help="regularisation L2 (logistique)")
    a = ap.parse_args()

    data = read_files(a.csv)
    if data is None:
        raise SystemExit("aucun fichier utilisable")
    outdir_default = os.path.dirname(os.path.abspath(a.csv[0]))
    done = sum(bool(process(k, data, outdir_default, a)) for k in a.kinds)
    print(f"\nTermine : {done}/{len(a.kinds)} methodes traitees.")


if __name__ == "__main__":
    main()
