#!/usr/bin/env python3
'''
A partir du CSV de timings (sortie C++, une seule table contenant les 6 methodes)
et d'un CSV de temps d'initialisation (init_times.csv, meme format de colonnes) :

1) lit le(s) fichier(s) speedup (plusieurs n_sweeps, plusieurs fichiers : concatenes)
   et le fichier init_times.csv ;
2) pour chaque methode (bits, nobits_indep, nobits_shared) dont les colonnes sont
   presentes, t0 est pris dans init_times.csv : mediane par (N, rho, alpha, beta),
   puis moyenne de ces medianes sur beta. t0 ne depend donc que de (N, rho, alpha)
   et est partage par tous les beta du fichier speedup. Ensuite t1 est ajuste
   dans t(S) = t0 + S*t1 a t0 fixe (moindres carres ponderes 1/t, forme fermee) ;
3) pour chaque paire (N, beta), ajuste la frontiere lineaire entre les deux regimes
       c1 * rho >= c2 * alpha + c3
   et ecrit boundary_<kind>.csv.

Tous les calculs sont faits sur la MEDIANE des temps.

Convention : la region "c1 rho >= c2 alpha + c3" est celle ou neighbors est plus lent
que overlaps (t1_nb >= t1_ov), i.e. ou overlaps gagne (grand rho).
La frontiere est definie a un facteur pres : on donne
   - c1 = 1 (donc rho = c2*alpha + c3 ; diverge si la frontiere est ~horizontale,
     alpha = const), p. ex. rho = alpha + 1/2  ->  c2 = 1, c3 = 0.5
   - la version normalisee c1^2 + c2^2 = 1 (colonnes *_unit), utile si la frontiere
     est presque horizontale dans le plan (rho, alpha), c1 -> 0.

Methode : regression logistique ponderee (poids |log(t1_nb/t1_ov)|, de sorte que les
cellules proches du ratio 1, bruitees, comptent peu) avec une petite regularisation L2.

Usage :
  python fit_boundary.py results/speedup.csv --init results/init_times.csv
  python fit_boundary.py a.csv b.csv c.csv --kinds bits --alpha-range 0.05 0.6 --rho-range 0.3 1
'''

import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

KEY = ["N", "rho", "alpha", "beta"]
KEY3 = ["N", "rho", "alpha"]   # cle de t0 (moyenne sur beta)
STAT = "median"
# kind -> prefixe des colonnes de temps (t_<prefixe>_{neighbors,overlaps}_median)
KINDS = {
    "bits":          "t_bitwise",
    "nobits_indep":  "t_classic_indep",
    "nobits_shared": "t_classic_shared",
}


# ----------------------------------------------------------------------------- 1) lecture

def _clean_keys(d, keys=KEY):
    d = d.copy()
    for k in keys:
        d[k] = d[k].astype(float).round(9)
    return d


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


def read_init(path):
    try:
        d = pd.read_csv(path)
    except Exception as e:
        print(f"  [erreur] {path}: illisible ({e})")
        return None
    miss = [c for c in KEY3 if c not in d.columns]
    if miss:
        print(f"  [erreur] {path}: colonnes manquantes {', '.join(miss)}")
        return None
    print(f"lu {path} (temps d'init): {len(d)} lignes")
    return d.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------- 2) t1 a t0 fixe

def init_t0(init, c_nb, c_ov):
    """t0 par (N, rho, alpha) : mediane par (N, rho, alpha, beta), puis moyenne sur beta.

    Si la colonne beta est absente de init_times.csv, on prend simplement
    la mediane sur toutes les lignes de la cellule (N, rho, alpha).
    """
    has_beta = "beta" in init.columns
    keys = KEY if has_beta else KEY3
    d = _clean_keys(init[keys + [c_nb, c_ov]], keys)
    # 1) mediane par cellule (y compris sur n_sweeps / repetitions eventuels)
    med = d.groupby(keys, as_index=False)[[c_nb, c_ov]].median()
    # 2) moyenne des medianes sur beta
    t0 = med.groupby(KEY3, as_index=False)[[c_nb, c_ov]].mean()
    return t0.rename(columns={c_nb: "t0_nb", c_ov: "t0_ov"})


def fit_cells(df, t0, c_nb, c_ov):
    """t = t0 + S*t1 par cellule et par methode, t0 connu (poids 1/t : bruit relatif).

    t1 = sum((t - t0) * S / t^2) / sum(S^2 / t^2)   (moindres carres ponderes)
    """
    d = _clean_keys(df[KEY + ["n_sweeps", c_nb, c_ov]])
    # mediane des mesures si plusieurs fichiers donnent la meme cellule / meme n_sweeps
    d = d.groupby(KEY + ["n_sweeps"], as_index=False)[[c_nb, c_ov]].median()
    d = d.merge(t0, on=KEY3, how="left")      # t0 partage entre tous les beta

    out = d[KEY].drop_duplicates().reset_index(drop=True)
    for tag, col in (("nb", c_nb), ("ov", c_ov)):
        S = d["n_sweeps"].to_numpy(float)
        t = d[col].to_numpy(float)
        t0v = d[f"t0_{tag}"].to_numpy(float)
        ok = np.isfinite(t) & np.isfinite(t0v) & (t > 0) & (S > 0)
        w = np.where(ok, 1.0 / np.where(t > 0, t, 1.0) ** 2, 0.0)
        tmp = d[KEY].copy()
        tmp["num"] = np.where(ok, (t - t0v) * S * w, 0.0)
        tmp["den"] = S ** 2 * w
        tmp["n"] = ok.astype(int)
        g = tmp.groupby(KEY, as_index=False).sum()
        g[f"t1_{tag}"] = np.where(g["n"] > 0, g["num"] / g["den"].where(g["den"] > 0), np.nan)
        out = out.merge(g[KEY + [f"t1_{tag}"]], on=KEY, how="left")
        out = out.merge(d[KEY + [f"t0_{tag}"]].drop_duplicates(KEY), on=KEY, how="left")
    return out


# ----------------------------------------------------------------------------- 3) frontiere

def fit_line(rho, alpha, ratio_nb_ov, lam):
    """Cherche (a, b, c) tels que  a*rho - b*alpha - c >= 0  <=>  t1_nb >= t1_ov."""
    y = (ratio_nb_ov >= 1.0).astype(float)
    if y.min() == y.max():
        return None

    w = np.maximum(np.abs(np.log(ratio_nb_ov)), 1e-6)

    # Ponderation equilibree par classe (style sklearn "balanced")
    n_tot = len(y)
    n_pos = y.sum()          # overlaps gagne (y == 1)
    n_neg = n_tot - n_pos    # neighbors gagne (y == 0)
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


def process(kind, data, init, outdir_default, a):
    c_nb = f"{KINDS[kind]}_neighbors_{STAT}"
    c_ov = f"{KINDS[kind]}_overlaps_{STAT}"
    print(f"\n[{kind}]")
    miss = [c for c in (c_nb, c_ov) if c not in data.columns]
    if miss:
        print(f"  [skip] colonnes absentes (speedup) : {', '.join(miss)}")
        return False
    miss = [c for c in (c_nb, c_ov) if c not in init.columns]
    if miss:
        print(f"  [skip] colonnes absentes (init_times) : {', '.join(miss)}")
        return False

    t0 = init_t0(init, c_nb, c_ov)
    fits = fit_cells(data, t0, c_nb, c_ov)
    n_nan = int(fits[["t1_nb", "t1_ov"]].isna().any(axis=1).sum())
    if n_nan:
        print(f"  [warn] {n_nan}/{len(fits)} cellules sans t0 ou t1 exploitable (absentes de init_times ?)")

    outdir = a.outdir or outdir_default
    os.makedirs(outdir, exist_ok=True)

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
    ap.add_argument("--init", default=None,
                    help="CSV des temps d'init (defaut : init_times.csv dans le dossier du premier CSV)")
    ap.add_argument("--kinds", nargs="*", choices=list(KINDS), default=list(KINDS),
                    help="methodes a traiter (defaut : toutes celles presentes)")
    ap.add_argument("--outdir", default=None, help="defaut : dossier du premier CSV")
    ap.add_argument("--min-cells", type=int, default=6,
                    help="cellules minimum par (N, beta) pour ajuster la frontiere")
    ap.add_argument("--alpha-range", nargs=2, type=float, default=None)
    ap.add_argument("--rho-range", nargs=2, type=float, default=None)
    ap.add_argument("--lam", type=float, default=1e-3, help="regularisation L2 (logistique)")
    a = ap.parse_args()

    outdir_default = os.path.dirname(os.path.abspath(a.csv[0]))
    init_path = a.init or os.path.join(outdir_default, "init_times.csv")

    data = read_files(a.csv)
    if data is None:
        raise SystemExit("aucun fichier speedup utilisable")
    init = read_init(init_path)
    if init is None:
        raise SystemExit("fichier init_times inutilisable")

    done = sum(bool(process(k, data, init, outdir_default, a)) for k in a.kinds)
    print(f"\nTermine : {done}/{len(a.kinds)} methodes traitees.")


if __name__ == "__main__":
    main()