#!/usr/bin/env python3
"""
Extract the unit costs from the loop-only slopes t1 stored in
loopfit_<kind>.csv (output of make_plots_loop.py).

Modes
-----
indep / shared (no bitwise), costs in units of c_n, per Metropolis step
(y = t1 / N), divided by the scale s:

  neighbors : y_nb / s = (1 - Pesc) * rho + c_fn * Pflip + o
  overlaps  : y_ov / s = (1 - Pesc) * (alpha*c_a + (1-rho)*c_nn)
                         + alpha * Pflip * c_f + c_fn * Pflip + o

bits (bitwise), costs in units of c_1 (c_1 = 1, c_j = c_1*log2(P),
c_mu = c_2*log2(N), escape cost c_es = c_u), same model as the plot script:

  neighbors : y_nb / s = (1 - Pesc) * rho * log2(P) + o
  overlaps  : y_ov / s = (1 - Pesc) * ((1-rho)*log2(P) + alpha*(c_2*log2(N) + c_u))
                         + Pesc * alpha * c_u + o
            = (1 - Pesc) * ((1-rho)*log2(P) + alpha*c_2*log2(N)) + alpha*c_u + o

  Fitted parameters: c_2 and c_u (in units of c_1), plus the overheads.
  WARNING: at a single N, log2(N) is constant, so c_2 and c_u are only
  separated through Pesc (beta dependence). Use --joint with several N
  to separate them properly.

Two fits are done:
  1) linear weighted least squares on the times (with outlier removal);
  2) direct robust fit of log(t_ov / t_nb) near the boundary. This is the fit
     that matters for the choice between the two methods.

Without --joint, each N is fitted separately (o in units of N*c, scale
s = R*N*c). With --joint, all N are fitted together: y = t1/N^2 and the
per-step overhead o enters as o/N.

Usage:
  python fit_costs.py results/loopfit_nobits_indep.csv  --mode indep
  python fit_costs.py results/loopfit_nobits_shared.csv --mode shared
  python fit_costs.py results/loopfit_bits.csv --mode bits --escape loose
  python fit_costs.py results/loopfit_bits.csv --mode bits --joint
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


def fit_one(df, a, label):
    """Run the linear and the direct fit on a frame (one N, or all N if --joint).

    Returns a dict with the results of the direct fit (NaN if skipped).
    """
    bits = a.mode == "bits"
    names = ["c_2", "c_u"] if bits else ["c_a", "c_nn", "c_f"]

    N = df["N"].to_numpy(float)
    rho, alpha, beta = (df[k].to_numpy(float) for k in ("rho", "alpha", "beta"))
    if a.joint:
        y_nb = df["t1_nb"].to_numpy(float) / N**2
        y_ov = df["t1_ov"].to_numpy(float) / N**2
        ocol = 1.0 / N            # per-step overhead, in units of c
    else:
        y_nb = df["t1_nb"].to_numpy(float) / N
        y_ov = df["t1_ov"].to_numpy(float) / N
        ocol = np.ones_like(rho)  # overhead in units of N*c

    Pf = pflip(alpha, rho, beta)
    Pe = pesc(alpha, rho, beta, N, a.escape) if a.mode in ("shared", "bits") \
        else np.zeros_like(rho)
    w = 1.0 - Pe
    LP = np.log2(alpha * N)       # log2(P), used by bits only
    LN = np.log2(N)

    # Model matrices, built once on all cells
    if bits:
        X_nb = np.column_stack([w * rho * LP, ocol])
        X_ov = np.column_stack([alpha * w * LN, alpha])
    else:
        X_nb = np.column_stack([w * rho, Pf, ocol])
        X_ov = np.column_stack([w * alpha, w * (1.0 - rho), alpha * Pf])

    summary = dict(N=float(N[0]) if not a.joint else np.nan, n_cells=len(df),
                   **{n: np.nan for n in names},
                   o_nb=np.nan, o_ov=np.nan, med_err=np.nan, wrong=np.nan, n_used=0)

    def fit(m):
        """Linear fit on the cells selected by mask m; residuals on all cells."""
        # 1) neighbors: unknowns (s, [s*c_fn], s*o)
        coef_nb, _ = wls(X_nb[m], y_nb[m])
        s = coef_nb[0]
        o = coef_nb[-1] / s
        c_fn = 0.0 if bits else coef_nb[1] / s
        res_nb = (X_nb @ coef_nb - y_nb) / y_nb

        # 2) overlaps: subtract the known part, weights from the full quantity
        y_ov_n = y_ov / s
        if bits:
            off = o * ocol + w * (1.0 - rho) * LP
        else:
            off = o * ocol + c_fn * Pf
        coef_ov, _ = wls(X_ov[m], (y_ov_n - off)[m], ref=y_ov_n[m])
        res_ov = (X_ov @ coef_ov + off - y_ov_n) / y_ov_n
        pred = (X_ov @ coef_ov + off) / ((X_nb @ coef_nb) / s)
        return s, c_fn, o, coef_ov, res_nb, res_ov, pred

    # ------------------------------------------------------------------ linear fit
    allm = np.ones(len(df), dtype=bool)
    p1 = fit(allm)
    keep = (abs(p1[4]) < a.cut) & (abs(p1[5]) < a.cut)
    print(f"outliers dropped: {(~keep).sum()} / {len(df)}")
    s, c_fn, o, coef_ov, res_nb, res_ov, pred = fit(keep)

    print(f"cells fitted: {keep.sum()}")
    print(f"first pass  (s, c_fn, o, {', '.join(names)}): "
          + " ".join(f"{v:.3g}" for v in (p1[0], p1[1], p1[2], *p1[3])))
    print(f"scale s = {s:.4g} s/step")
    print("\nLinear fit, costs in units of " + ("c_1" if bits else "c_n") + ":")
    for n, v in zip(names, coef_ov):
        print(f"  {n:<4} = {v:.3f}")
    if not bits:
        print(f"  c_fn (flip cost in neighbors) = {c_fn:.3f}")
    print(f"  overhead o (shared)           = {o:.3f}")

    print("\nRelative residuals on fitted cells (median |res|, max |res|):")
    print(f"  neighbors: {np.median(abs(res_nb[keep])):.3f}, {abs(res_nb[keep]).max():.3f}")
    print(f"  overlaps : {np.median(abs(res_ov[keep])):.3f}, {abs(res_ov[keep]).max():.3f}")
    for n, v in list(zip(names, coef_ov)) + [("c_fn", c_fn), ("o", o)]:
        if v < 0:
            print(f"  [warn] {n} < 0: model misspecified or too few cells")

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
        if bits:
            c2, cu, o_nb, o_ov = th
            num = w * (1.0 - rho) * LP + alpha * w * LN * c2 + alpha * cu + o_ov * ocol
            den = w * rho * LP + o_nb * ocol
        else:
            ca, cnn, cf, o_nb, o_ov = th
            num = w * (alpha * ca + (1.0 - rho) * cnn) + alpha * Pf * cf + o_ov * ocol
            den = w * rho + o_nb * ocol
        return num / den

    def resid(th):
        return (np.log(ratio_model(th)) - np.log(meas))[sel]

    # start from the linear fit, clipped inside the bounds
    ub = 30.0 if bits else 5.0
    th0 = np.clip([*coef_ov, o, o], 0.01, ub - 0.1)
    npar = len(th0)
    sol = least_squares(resid, th0, loss="soft_l1", f_scale=0.2,
                        bounds=([0.0] * npar, [ub] * npar))
    pars = sol.x[:-2]
    o_nb2, o_ov2 = sol.x[-2:]
    pred2 = ratio_model(sol.x)
    wrong2 = np.sign(np.log(pred2)) != np.sign(np.log(meas))
    med_err = float(np.median(abs(np.log(pred2 / meas))))

    print("\nDirect fit of log(ratio):")
    print("  " + "  ".join(f"{n}={v:.3f}" for n, v in zip(names, pars))
          + f"  o_nb={o_nb2:.3f}  o_ov={o_ov2:.3f}")
    print(f"  cells used: {sel.sum()} / {len(df)}   (rcut = {a.rcut:g})")
    print(f"  median |log(pred/meas)| = {med_err:.3f}")
    print(f"  cells on the wrong side of ratio = 1: {wrong2.sum()} / {len(df)}")
    print(f"  o_ov - o_nb = {o_ov2 - o_nb2:.3f}  (shift of the boundary)")
    if bits and a.escape != "loose":
        print("  [note] the plot script uses the loose Pesc; use --escape loose to match it")

    # Wrong-side cells far from ratio = 1 are real model errors,
    # those close to 1 are within the noise.
    print("  wrong-side cells by distance to ratio = 1:")
    for thr in (0.05, 0.1, 0.2, 0.3):
        far = abs(np.log(meas)) > thr
        print(f"    |log ratio| > {thr}: {(wrong2 & far).sum()} / {far.sum()}")

    # Parameter correlation warning (c_2 / c_u are often collinear in bits)
    if bits:
        J = sol.jac[:, :2]
        if np.all(np.linalg.norm(J, axis=0) > 0):
            cos = abs(J[:, 0] @ J[:, 1]) / (np.linalg.norm(J[:, 0]) * np.linalg.norm(J[:, 1]))
            print(f"  |cos| between c_2 and c_u sensitivities = {cos:.3f}"
                  + ("   [collinear: c_2 and c_u not separable]" if cos > 0.98 else ""))

    summary.update({n: v for n, v in zip(names, pars)})
    summary.update(o_nb=o_nb2, o_ov=o_ov2, med_err=med_err,
                   wrong=int(wrong2.sum()), n_used=int(sel.sum()))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--mode", choices=["indep", "shared", "bits"], required=True)
    ap.add_argument("--escape", choices=["loose", "tight", "auto"], default="auto")
    ap.add_argument("--N", type=float, default=None,
                    help="restrict to this N (default: every N found)")
    ap.add_argument("--joint", action="store_true",
                    help="fit all N together (y = t1/N^2, overhead o/N); "
                         "needed to separate c_2 from c_u in bits mode")
    ap.add_argument("--cut", type=float, default=1.0,
                    help="relative residual above which a cell is an outlier (linear fit)")
    ap.add_argument("--rcut", type=float, default=3.0,
                    help="direct fit keeps cells with 1/rcut < ratio < rcut (default 3)")
    ap.add_argument("--min-cells", type=int, default=12,
                    help="skip a group with fewer valid cells than this (default 12)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.N is not None:
        df = df[np.isclose(df["N"], a.N)]
    df = df[(df["t1_nb"] > 0) & (df["t1_ov"] > 0)].dropna(subset=["t1_nb", "t1_ov"])
    if df.empty:
        raise SystemExit("no valid cell (t1 > 0)")

    Ns = sorted(df["N"].astype(float).unique())
    print(f"mode: {a.mode}   escape: {a.escape}   joint: {a.joint}   N found: "
          + ", ".join(f"{n:g}" for n in Ns))

    groups = [("all N", df)] if a.joint else \
        [(f"N = {n:g}", df[np.isclose(df["N"].astype(float), n)]) for n in Ns]

    rows = []
    for label, sub in groups:
        print("\n" + "=" * 70)
        print(f"{label}   ({len(sub)} valid cells)")
        print("=" * 70)
        if len(sub) < a.min_cells:
            print(f"[skip] fewer than {a.min_cells} valid cells")
            continue
        try:
            rows.append(fit_one(sub, a, label))
        except Exception as e:  # one group never kills the others
            print(f"[error] {label}: {e}")

    if rows:
        tab = pd.DataFrame(rows)
        print("\n" + "=" * 70)
        print(f"SUMMARY of the direct fits (mode {a.mode}, rcut = {a.rcut:g})")
        print("=" * 70)
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()