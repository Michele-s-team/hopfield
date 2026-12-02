#!/usr/bin/env python3
"""
Extract the unit costs (in units of c_n) from the loop-only slopes t1
stored in loopfit_<kind>.csv (output of make_plots_loop.py).

If the CSV contains several N, each N is fitted separately (the scale
s = R * N * c_n and the overhead o depend on N, so a joint fit would be wrong).
Use --N to restrict to a single N.

Model, per Metropolis step (y = t1 / N), divided by the scale s = R * N * c_n:

  neighbors : y_nb / s = (1 - Pesc) * rho + c_fn * Pflip + o
  overlaps  : y_ov / s = (1 - Pesc) * (alpha*c_a + (1-rho)*c_nn)
                         + alpha * Pflip * c_f + c_fn * Pflip + o

  (shared mode: Pesc from the escape threshold; indep mode: Pesc = 0.
   An escaped step flips all replicas, so its overlaps cost is taken
   equal to a flip, c_es = c_f.)

Two fits are done for each N:
  1) linear weighted least squares on the times (with outlier removal),
     which gives a starting point;
  2) direct robust fit of log(t_ov / t_nb) near the boundary, with
     5 positive parameters (c_a, c_nn, c_f, o_nb, o_ov). This is the fit
     that matters for the choice between the two methods.

A summary table of the direct fits (one row per N) is printed at the end.

Usage:
  python fit_costs.py results/loopfit_nobits_indep.csv  --mode indep
  python fit_costs.py results/loopfit_nobits_shared.csv --mode shared --escape auto
  python fit_costs.py results/loopfit_nobits_indep.csv  --mode indep --N 1024 --rcut 2
"""

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def pflip(alpha, rho, beta):
    t = beta * np.sqrt(alpha * rho)
    return (1.0 + 1.6 * t + 3.27 * t * t) ** -0.5


def pesc(alpha, rho, beta, N, escape):
    """Escape probability exp(-2 beta M / N) for the chosen threshold M."""
    P = alpha * N
    d = rho * (N - 1)
    loose = P * d                                # M = P * degree
    tight = d * np.sqrt(2.0 * P / np.pi)         # M ~ degree * sqrt(2P/pi)
    if escape == "loose":
        M = loose
    elif escape == "tight":
        M = tight
    else:  # "auto": same condition as compute_escapes() in the C++ code
        use_tight = beta * rho * np.sqrt(P) <= np.log(20.0) * np.sqrt(np.pi / 2) / 2
        M = np.where(use_tight, tight, loose)
    return np.exp(-2.0 * beta * M / N)


def wls(X, y, ref=None):
    """Weighted least squares; weights 1/ref (relative noise), ref defaults to y."""
    ref = y if ref is None else ref
    w = 1.0 / ref
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    res = (X @ coef - y) / ref
    return coef, res


def fit_one(df, a):
    """Run the linear and the direct fit on a frame containing a single N.

    Returns a dict with the results of the direct fit (NaN if it was skipped).
    """
    N = df["N"].to_numpy(float)
    rho, alpha, beta = (df[k].to_numpy(float) for k in ("rho", "alpha", "beta"))
    y_nb = df["t1_nb"].to_numpy(float) / N
    y_ov = df["t1_ov"].to_numpy(float) / N

    Pf = pflip(alpha, rho, beta)
    Pe = pesc(alpha, rho, beta, N, a.escape) if a.mode == "shared" else np.zeros_like(rho)
    w = 1.0 - Pe

    # Model matrices, built once on all cells
    X_nb = np.column_stack([w * rho, Pf, np.ones_like(rho)])
    X_ov = np.column_stack([w * alpha, w * (1.0 - rho), alpha * Pf])

    summary = dict(N=float(N[0]), n_cells=len(df), c_a=np.nan, c_nn=np.nan, c_f=np.nan,
                   o_nb=np.nan, o_ov=np.nan, med_err=np.nan, wrong=np.nan, n_used=0)

    def fit(m):
        """Linear fit on the cells selected by mask m; residuals on all cells."""
        # 1) neighbors: unknowns (s, s*c_fn, s*o)
        (s, s_fn, s_o), _ = wls(X_nb[m], y_nb[m])
        c_fn, o = s_fn / s, s_o / s
        res_nb = (X_nb @ np.array([s, s_fn, s_o]) - y_nb) / y_nb

        # 2) overlaps: o and c_fn*Pf are shared with neighbors, so subtract them;
        #    weights come from the full quantity y_ov / s
        y_ov_n = y_ov / s
        target = y_ov_n - o - c_fn * Pf
        (c_a, c_nn, c_f), _ = wls(X_ov[m], target[m], ref=y_ov_n[m])
        res_ov = (X_ov @ np.array([c_a, c_nn, c_f]) - target) / y_ov_n
        return s, c_fn, o, c_a, c_nn, c_f, res_nb, res_ov

    # ------------------------------------------------------------------ linear fit
    allm = np.ones(len(df), dtype=bool)
    *p1, res_nb, res_ov = fit(allm)

    keep = (abs(res_nb) < a.cut) & (abs(res_ov) < a.cut)
    print(f"outliers dropped: {(~keep).sum()} / {len(df)}")
    s, c_fn, o, c_a, c_nn, c_f, res_nb, res_ov = fit(keep)

    print(f"cells fitted: {keep.sum()}")
    print("first pass  (s, c_fn, o, c_a, c_nn, c_f): "
          + " ".join(f"{v:.3g}" for v in p1))
    print(f"scale s = R*N*c_n = {s:.4g} s/step")
    print("\nLinear fit, costs in units of c_n:")
    print(f"  c_a  = {c_a:.3f}")
    print(f"  c_nn = {c_nn:.3f}")
    print(f"  c_f  = {c_f:.3f}")
    print(f"  c_fn (flip cost in neighbors) = {c_fn:.3f}")
    print(f"  overhead o (shared)           = {o:.3f}")

    print("\nRelative residuals on fitted cells (median |res|, max |res|):")
    print(f"  neighbors: {np.median(abs(res_nb[keep])):.3f}, {abs(res_nb[keep]).max():.3f}")
    print(f"  overlaps : {np.median(abs(res_ov[keep])):.3f}, {abs(res_ov[keep]).max():.3f}")
    for name, v in (("c_a", c_a), ("c_nn", c_nn), ("c_f", c_f), ("c_fn", c_fn), ("o", o)):
        if v < 0:
            print(f"  [warn] {name} < 0: model misspecified or too few cells")

    # Predicted ratio t_ov / t_nb per cell (all cells, outliers included)
    pred = (X_ov @ np.array([c_a, c_nn, c_f]) + o + c_fn * Pf) \
        / (X_nb @ np.array([1.0, c_fn, o]))
    meas = y_ov / y_nb
    print(f"\nratio t_ov/t_nb: median |pred/meas - 1| = {np.median(abs(pred / meas - 1)):.3f}")
    wrong = np.sign(np.log(pred)) != np.sign(np.log(meas))
    print(f"cells on the wrong side of ratio = 1: {wrong.sum()} / {len(df)}")

    # ------------------------------------------------------------------ direct fit of log(ratio)
    sel = abs(np.log(meas)) < np.log(a.rcut)
    if sel.sum() < 6:
        print(f"\n[skip] direct fit: only {sel.sum()} cells with 1/{a.rcut:g} < ratio < {a.rcut:g}")
        return summary

    def ratio_model(th):
        ca, cnn, cf, o_nb, o_ov = th
        num = w * (alpha * ca + (1.0 - rho) * cnn) + alpha * Pf * cf + o_ov
        den = w * rho + o_nb
        return num / den

    def resid(th):
        return (np.log(ratio_model(th)) - np.log(meas))[sel]

    # start from the linear fit, clipped inside the bounds
    th0 = np.clip([c_a, c_nn, c_f, o, o], 0.01, 4.9)
    sol = least_squares(resid, th0, loss="soft_l1", f_scale=0.2,
                        bounds=([0.0] * 5, [5.0] * 5))
    c_a2, c_nn2, c_f2, o_nb2, o_ov2 = sol.x
    pred2 = ratio_model(sol.x)
    wrong2 = np.sign(np.log(pred2)) != np.sign(np.log(meas))
    med_err = float(np.median(abs(np.log(pred2 / meas))))

    print("\nDirect fit of log(ratio):")
    print(f"  c_a={c_a2:.3f}  c_nn={c_nn2:.3f}  c_f={c_f2:.3f}  "
          f"o_nb={o_nb2:.3f}  o_ov={o_ov2:.3f}")
    print(f"  cells used: {sel.sum()} / {len(df)}   (rcut = {a.rcut:g})")
    print(f"  median |log(pred/meas)| = {med_err:.3f}")
    print(f"  cells on the wrong side of ratio = 1: {wrong2.sum()} / {len(df)}")
    print(f"  o_ov - o_nb = {o_ov2 - o_nb2:.3f}  (shift of the boundary, in units of N*c_n)")

    # Wrong-side cells that are far from ratio = 1 are real model errors;
    # those close to 1 are within the noise.
    print("  wrong-side cells by distance to ratio = 1:")
    for thr in (0.05, 0.1, 0.2, 0.3):
        far = abs(np.log(meas)) > thr
        print(f"    |log ratio| > {thr}: {(wrong2 & far).sum()} / {far.sum()}")

    summary.update(c_a=c_a2, c_nn=c_nn2, c_f=c_f2, o_nb=o_nb2, o_ov=o_ov2,
                   med_err=med_err, wrong=int(wrong2.sum()), n_used=int(sel.sum()))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--mode", choices=["indep", "shared"], required=True)
    ap.add_argument("--escape", choices=["loose", "tight", "auto"], default="auto")
    ap.add_argument("--N", type=float, default=None,
                    help="restrict to this N (default: fit every N found, separately)")
    ap.add_argument("--cut", type=float, default=1.0,
                    help="relative residual above which a cell is an outlier (linear fit)")
    ap.add_argument("--rcut", type=float, default=3.0,
                    help="direct fit keeps cells with 1/rcut < ratio < rcut (default 3)")
    ap.add_argument("--min-cells", type=int, default=12,
                    help="skip an N with fewer valid cells than this (default 12)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.N is not None:
        df = df[np.isclose(df["N"], a.N)]
    df = df[(df["t1_nb"] > 0) & (df["t1_ov"] > 0)].dropna(subset=["t1_nb", "t1_ov"])
    if df.empty:
        raise SystemExit("no valid cell (t1 > 0)")

    Ns = sorted(df["N"].astype(float).unique())
    print(f"mode: {a.mode}   escape: {a.escape}   N found: "
          + ", ".join(f"{n:g}" for n in Ns))

    rows = []
    for n in Ns:
        sub = df[np.isclose(df["N"].astype(float), n)]
        print("\n" + "=" * 70)
        print(f"N = {n:g}   ({len(sub)} valid cells)")
        print("=" * 70)
        if len(sub) < a.min_cells:
            print(f"[skip] fewer than {a.min_cells} valid cells")
            continue
        try:
            rows.append(fit_one(sub, a))
        except Exception as e:  # one N never kills the others
            print(f"[error] N = {n:g}: {e}")

    if rows:
        tab = pd.DataFrame(rows)
        print("\n" + "=" * 70)
        print(f"SUMMARY of the direct fits (mode {a.mode}, rcut = {a.rcut:g})")
        print("=" * 70)
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()