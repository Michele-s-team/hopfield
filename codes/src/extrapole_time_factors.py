#!/usr/bin/env python3
"""
Extract the unit costs (in units of c_n) from the loop-only slopes t1
stored in loopfit_<kind>.csv (output of make_plots_loop.py).

Model, per Metropolis step (y = t1 / N), divided by the scale s = R * N * c_n:

  neighbors : y_nb / s = (1 - Pesc) * rho + o
  overlaps  : y_ov / s = (1 - Pesc) * (alpha*c_a + (1-rho)*c_nn)
                         + alpha * Pflip * c_f + o_ov

  (shared mode: Pesc from the escape threshold; indep mode: Pesc = 0.
   An escaped step flips all replicas, so its overlaps cost is taken
   equal to a flip, c_es = c_f.)

o is the per-step overhead (spin draw, RNG, replica loop) in units of N*c_n.

Usage:
  python fit_costs.py results/loopfit_nobits_indep.csv  --mode indep
  python fit_costs.py results/loopfit_nobits_shared.csv --mode shared --escape auto
"""

import argparse
import numpy as np
import pandas as pd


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


def wls(X, y):
    """Weighted least squares with weights 1/y (relative noise)."""
    w = 1.0 / y
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    res = (X @ coef - y) / y
    return coef, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--mode", choices=["indep", "shared"], required=True)
    ap.add_argument("--escape", choices=["loose", "tight", "auto"], default="auto")
    ap.add_argument("--N", type=float, default=None, help="restrict to this N")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.N is not None:
        df = df[np.isclose(df["N"], a.N)]
    df = df[(df["t1_nb"] > 0) & (df["t1_ov"] > 0)].dropna(subset=["t1_nb", "t1_ov"])
    if df.empty:
        raise SystemExit("no valid cell (t1 > 0)")

    N = df["N"].to_numpy(float)
    rho, alpha, beta = (df[k].to_numpy(float) for k in ("rho", "alpha", "beta"))
    y_nb = df["t1_nb"].to_numpy(float) / N
    y_ov = df["t1_ov"].to_numpy(float) / N

    Pf = pflip(alpha, rho, beta)
    Pe = pesc(alpha, rho, beta, N, a.escape) if a.mode == "shared" else np.zeros_like(rho)
    w = 1.0 - Pe

    # 1) neighbors: y_nb = s * (w*rho) + s*o   -> unknowns (s, s*o)
    X_nb = np.column_stack([w * rho, np.ones_like(rho)])
    (s, s_o), res_nb = wls(X_nb, y_nb)
    o_nb = s_o / s

    # 2) overlaps, in units of s: unknowns (c_a, c_nn, c_f, o_ov)
    z = y_ov / s
    X_ov = np.column_stack([w * alpha, w * (1.0 - rho), alpha * Pf, np.ones_like(rho)])
    (c_a, c_nn, c_f, o_ov), res_ov = wls(X_ov, z)

    print(f"cells used: {len(df)}   mode: {a.mode}   escape: {a.escape}")
    print(f"scale s = R*N*c_n = {s:.4g} s/step")
    print("\nCosts in units of c_n:")
    print(f"  c_a  = {c_a:.3f}")
    print(f"  c_nn = {c_nn:.3f}")
    print(f"  c_f  = {c_f:.3f}")
    print(f"  overhead o (neighbors) = {o_nb:.3f}   o (overlaps) = {o_ov:.3f}"
          "   [should agree]")
    print("\nRelative residuals (median |res|, max |res|):")
    print(f"  neighbors: {np.median(abs(res_nb)):.3f}, {abs(res_nb).max():.3f}")
    print(f"  overlaps : {np.median(abs(res_ov)):.3f}, {abs(res_ov).max():.3f}")
    for name, v in (("c_a", c_a), ("c_nn", c_nn), ("c_f", c_f)):
        if v < 0:
            print(f"  [warn] {name} < 0: model misspecified or too few cells")

    # Predicted ratio t_ov / t_nb per cell, to compare with the measured one
    pred = (X_ov @ np.array([c_a, c_nn, c_f, o_ov])) / (X_nb @ np.array([1.0, o_nb]))
    meas = y_ov / y_nb
    print(f"\nratio t_ov/t_nb: median |pred/meas - 1| = {np.median(abs(pred / meas - 1)):.3f}")
    wrong = np.sign(np.log(pred)) != np.sign(np.log(meas))
    print(f"cells on the wrong side of ratio = 1: {wrong.sum()} / {len(df)}")


if __name__ == "__main__":
    main()