import numpy as np
import glob
import os
import re
from collections import Counter
import pandas as pd

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
METHOD     = "bits"                        # puis "nobits"
base_dir   = f"../../results/Hopfield/indep/{METHOD}"
output_dir = f"{base_dir}/moments"

C_WINDOW  = 6.0    # critère de Sokal : W >= C_WINDOW * tau(W)
B_BOOT    = 2000   # rééchantillonnages bootstrap (sur les runs)
OBS       = ("am", "m2", "m4")             # m*, m*^2, m*^4, avec m* = max_mu |m_mu|
KEYS      = ["beta", "N", "alpha"]

# Arborescence attendue :
#   {base_dir}/{beta}/{N}/{alpha}/run_{k}/overlaps/overlaps_r{r}.csv
# CSV attendu : 1re colonne = sweep, puis une colonne par motif.

# ─────────────────────────────────────────────
# ARBORESCENCE
# ─────────────────────────────────────────────
def param_dirs(parent, key):
    """[(valeur, chemin)] pour les dossiers 'beta_2.0', 'beta2.0', 'beta=2.0' ou '2.0'."""
    pat = re.compile(rf"(?:{key})?[_=]?(\d+(?:\.\d*)?(?:[eE]-?\d+)?)", re.IGNORECASE)
    found = []
    for p in glob.glob(os.path.join(parent, "*")):
        m = pat.fullmatch(os.path.basename(p))
        if m and os.path.isdir(p):
            found.append((float(m.group(1)), p))
    return sorted(found)

# ─────────────────────────────────────────────
# OVERLAPS
# ─────────────────────────────────────────────

def load_overlap(path):
    """Return (sweeps, m*(t)) or (None, None) with a diagnostic."""

    try:
        df = pd.read_csv(path)

        if df.empty:
            print(f"    [INVALID] {path}: empty CSV")
            return None, None

        if df.shape[1] < 2:
            print(f"    [INVALID] {path}: only {df.shape[1]} column(s)")
            return None, None

        sweeps = df.iloc[:, 0].to_numpy(dtype=float)
        ov = df.iloc[:, 1:].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)

    except Exception as e:
        print(f"    [INVALID] {path}: read/conversion error: {e}")
        return None, None

    if len(sweeps) == 0:
        print(f"    [INVALID] {path}: no measurements")
        return None, None

    if not np.isfinite(sweeps).all():
        bad = np.where(~np.isfinite(sweeps))[0]
        print(f"    [INVALID] {path}: invalid sweep values at rows {bad[:10]}")
        return None, None

    if np.isnan(ov).any():
        bad = np.argwhere(np.isnan(ov))
        print(f"    [INVALID] {path}: NaN overlaps at positions {bad[:10].tolist()}")
        return None, None

    if not np.isfinite(ov).all():
        bad = np.argwhere(~np.isfinite(ov))
        print(f"    [INVALID] {path}: infinite overlaps at positions {bad[:10].tolist()}")
        return None, None

    if np.abs(ov).max() > 1 + 1e-9:
        print(
            f"    [INVALID] {path}: |overlap| > 1 "
            f"(max = {np.abs(ov).max():.12g})"
        )
        return None, None

    return sweeps, np.abs(ov).max(axis=1)


def load_run(run_dir):
    """
    Load all replicas of a run.
    Return ({r: m(t)}, sweeps) or (None, None) if unusable.
    """
    print(f"\nDEBUG run_dir: {os.path.abspath(run_dir)}")
    print(f"DEBUG directory exists: {os.path.isdir(run_dir)}")

    for root, dirs, fs in os.walk(run_dir):
        print(f"DEBUG root: {root}")
        print(f"DEBUG subdirectories: {dirs}")
        print(f"DEBUG overlap files: {[f for f in fs if f.startswith('overlaps_r')]}")

    files = sorted(
        os.path.join(root, f)
        for root, _, fs in os.walk(run_dir)
        for f in fs if re.fullmatch(r"overlaps_r\d+\.csv", f)
    )

    if not files:
        print(f"    [INVALID] {run_dir}: no overlap files found")
        return None, None

    reps, sweeps = {}, None

    for f in files:
        sw, m = load_overlap(f)

        if m is None:
            print(f"    [REJECTED RUN] {run_dir}")
            return None, None

        r = int(re.search(
            r"overlaps_r(\d+)\.csv", os.path.basename(f)
        ).group(1))

        reps[r] = m

        if sweeps is None or len(sw) < len(sweeps):
            sweeps = sw

    print(f"    [VALID] {run_dir}: {len(reps)} replicas loaded")

    return reps, sweeps

# ─────────────────────────────────────────────
# TEMPS DE CORRELATION (une fois par point)
# ─────────────────────────────────────────────
def mean_acf(series):
    """
    series : (n_t, n_series) -> autocorrélation normalisée, moyennée sur toutes
    les séries (répliques de tous les runs).
    """
    x = series - series.mean(axis=0, keepdims=True)
    n = x.shape[0]
    f = np.fft.rfft(x, 2 * n, axis=0)
    C = np.fft.irfft(f * np.conj(f), axis=0)[:n]
    C = C.mean(axis=1) / n
    if C[0] <= 1e-20:
        return None
    return C / C[0]

def tau_int_sokal(rho, c=C_WINDOW):
    n = len(rho)
    tau_w = np.cumsum(rho) - 0.5
    lags = np.arange(n)
    ok = np.where(lags >= c * tau_w)[0]
    if len(ok) == 0:
        return max(tau_w[-1], 0.5), n - 1, False
    W = int(ok[0])
    return max(tau_w[W], 0.5), W, True

def tau_for_point(series):
    rho = mean_acf(series)
    if rho is None:                      # série constante (ex. T très bas)
        return 0.5, 0, False
    return tau_int_sokal(rho)

# ─────────────────────────────────────────────
# V / V0 et rho
#   Si chaque run a ses propres motifs, rho mesure la part de la variance
#   due au désordre (et non un défaut d'indépendance des répliques).
# ─────────────────────────────────────────────
V0_MIN = 1e-20     # en dessous : répliques identiques à la précision machine

def vv0_rho_runs(xbar, s2, n):
    V  = np.var(xbar, ddof=1)
    V0 = np.mean(s2) / n
    if not np.isfinite(V0) or V0 <= V0_MIN:
        return V, V0, np.inf, 1.0, True            # dégénéré
    r = V / V0
    return V, V0, r, (r - 1) / (r + n - 1), False

def rho_bootstrap_runs(xbar, s2, n, B=B_BOOT, seed=0):
    """IC à 95 % par bootstrap sur les RUNS."""
    rng = np.random.default_rng(seed)
    R = len(xbar)
    est = []
    for _ in range(B):
        i = rng.integers(0, R, R)
        est.append(vv0_rho_runs(xbar[i], s2[i], n)[3])
    est = np.array(est)
    est = est[np.isfinite(est)]
    if len(est) < 10:
        return np.nan, np.nan
    return tuple(np.percentile(est, [2.5, 97.5]))

def stats_from_runs_file(path):
    """Une ligne de stats pour un (beta, N, alpha), depuis le fichier 'runs'."""
    d = pd.read_csv(path)
    R, n = len(d), int(d["n_rep"].iloc[0])
    dt = float(d["dt"].iloc[0])
    st = {"beta": float(d["beta"].iloc[0]), "N": int(d["N"].iloc[0]),
          "alpha": float(d["alpha"].iloc[0]),
          "n_runs": R, "n_rep": n, "n_t": int(d["n_t"].iloc[0]), "dt": dt}
    for name in OBS:
        xbar, s2 = d[name].to_numpy(), d[f"s2_{name}"].to_numpy()
        V, V0, ratio, rho, degen = vv0_rho_runs(xbar, s2, n)
        lo, hi = (np.nan, np.nan) if degen else rho_bootstrap_runs(xbar, s2, n)
        tau = float(d[f"tau_{name}"].iloc[0])
        st.update({
            f"mean_{name}": xbar.mean(),
            f"err_{name}":  xbar.std(ddof=1) / np.sqrt(R),     # erreur ENTRE RUNS
            f"V_{name}": V, f"V0_{name}": V0, f"VV0_{name}": ratio,
            f"rho_{name}": rho, f"rho_{name}_lo": lo, f"rho_{name}_hi": hi,
            f"degenerate_{name}": int(degen),
            f"tau_{name}": tau, f"tau_{name}_sw": tau * dt,
            f"W_{name}": int(d[f"W_{name}"].iloc[0]), f"Wok_{name}": int(d[f"Wok_{name}"].iloc[0]),
        })
    return st

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
summary_path = os.path.join(output_dir, "mstar_summary.csv")  # 1 ligne par (beta, N, alpha)

def runs_file_is_valid(path):
    if not os.path.exists(path):
        return False
    try:
        d = pd.read_csv(path)
        return (not d.empty) and all(c in d.columns for c in ("n_rep", "tau_am", "s2_am"))
    except Exception:
        return False

def build_summary():
    """Résumé global, reconstruit depuis les fichiers 'runs'. Aucun recalcul lourd."""
    rows = []
    for p in sorted(glob.glob(os.path.join(output_dir, "beta*", "N*", "alpha*_runs.csv"))):
        try:
            rows.append(stats_from_runs_file(p))
        except Exception as e:
            print(f"  Warning: cannot read {p}: {e}")
    if not rows:
        print("No *_runs.csv found, summary not written")
        return
    pd.DataFrame(rows).sort_values(KEYS).to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}  ({len(rows)} points)")

def process_point(beta, N, alpha, a_dir):
    out_dir = os.path.join(output_dir, f"beta{beta:g}", f"N{N}")
    os.makedirs(out_dir, exist_ok=True)
    reps_file = os.path.join(out_dir, f"alpha{alpha:g}.csv")       # toutes les répliques
    runs_file = os.path.join(out_dir, f"alpha{alpha:g}_runs.csv")  # une ligne par run

    if os.path.exists(reps_file) and runs_file_is_valid(runs_file):
        print(f"\nalpha = {alpha:g} - already done, skipped")
        return

    print(f"\nProcessing alpha = {alpha:g}...")

    # ── 1) chargement des runs ──
    runs, sweeps = {}, {}
    for rd in glob.glob(os.path.join(a_dir, "run_*")):
        mk = re.search(r"run_(\d+)$", rd)
        if not mk:
            continue
        k = int(mk.group(1))
        reps, sw = load_run(rd)
        if reps is None:
            print(f"  run {k}: unusable, dropped")
            continue
        runs[k], sweeps[k] = reps, sw
    if len(runs) < 2:
        print(f"  Warning: {len(runs)} usable run(s), skipping")
        return

    # runs incomplets : on garde la longueur modale
    n_ts = {k: min(len(m) for m in d.values()) for k, d in runs.items()}
    n_full = Counter(n_ts.values()).most_common(1)[0][0]
    for k in [k for k, v in n_ts.items() if v != n_full]:
        print(f"  run {k}: {n_ts[k]} mesures au lieu de {n_full}, dropped")
        del runs[k]
    if len(runs) < 2:
        print("  Warning: fewer than 2 complete runs, skipping")
        return

    # répliques communes à tous les runs
    reps_all = [set(d) for d in runs.values()]
    reps = sorted(set.intersection(*reps_all))
    if not reps:
        print("  Warning: no common replica, skipping")
        return
    if any(len(s) != len(reps) for s in reps_all):
        print("  Warning: different replica sets across runs, using the common ones")
    ks = sorted(runs)
    R, nrep = len(ks), len(reps)

    start = 0
    n_t = n_full - start
    sw = sweeps[ks[0]][:n_full]
    dt = float(np.median(np.diff(sw))) if n_full > 1 else 1.0

    # M[k, r, t]
    M = np.stack([[runs[k][r][start:n_full] for r in reps] for k in ks])
    series = {"am": M, "m2": M**2, "m4": M**4}

    print(f"  R = {R} runs, {nrep} répliques/run, n_mesures = {n_t}, pas = {dt:g} sweeps")

    # ── 2) tau_int : une fois par point ──
    tau, W, ok = {}, {}, {}
    for name in OBS:
        S = series[name].transpose(2, 0, 1).reshape(n_t, R * nrep)
        tau[name], W[name], ok[name] = tau_for_point(S)
        print(f"  [{name}] tau_int = {tau[name]:.2f} mesures "
              f"({tau[name]*dt:.0f} sweeps) | W = {W[name]} | "
              f"test W >= {C_WINDOW:g}*tau : {'OK' if ok[name] else 'ECHEC'}")

    # ── 3) moyennes temporelles par run et par réplique ──
    X, dX = {}, {}
    for name in OBS:
        n_eff = n_t / (2 * tau[name])
        X[name]  = series[name].mean(axis=2)
        dX[name] = (series[name].std(axis=2, ddof=1) / np.sqrt(n_eff)
                    if n_t > 1 else np.zeros((R, nrep)))

    # ── 4) FICHIER 1 : R x nrep lignes ──
    rows = []
    for ik, k in enumerate(ks):
        for ir, r in enumerate(reps):
            row = {"run": k, "r": r}
            for name in OBS:
                row[name] = X[name][ik, ir]
                row["d" + name] = dX[name][ik, ir]
            rows.append(row)
    tmp = reps_file + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, reps_file)

    # ── 5) FICHIER 2 : R lignes ──
    rows_run = []
    for ik, k in enumerate(ks):
        row = {"run": k, "beta": beta, "N": N, "alpha": alpha,
               "n_rep": nrep, "n_t": n_t, "dt": dt}
        for name in OBS:
            x = X[name][ik]
            row[name]              = x.mean()
            row[f"s2_{name}"]      = x.var(ddof=1)
            row[f"err_rep_{name}"] = x.std(ddof=1) / np.sqrt(nrep)
        for name in OBS:
            row[f"tau_{name}"] = tau[name]
            row[f"W_{name}"]   = W[name]
            row[f"Wok_{name}"] = int(ok[name])
        rows_run.append(row)
    tmp = runs_file + ".tmp"           # écrit EN DERNIER : s'il existe, ce point est fini
    pd.DataFrame(rows_run).to_csv(tmp, index=False)
    os.replace(tmp, runs_file)

    # ── 6) affichage ──
    st = stats_from_runs_file(runs_file)
    print("  moments (± erreur entre runs) :")
    for name in OBS:
        print(f"    <{name:>2}> = {st[f'mean_{name}']:+.5f} ± {st[f'err_{name}']:.5f}")
    for name in OBS:
        flag = "  [DEGENERE: répliques identiques]" if st[f"degenerate_{name}"] else ""
        print(f"  [{name}] V/V0 = {st[f'VV0_{name}']:.3f} | rho = {st[f'rho_{name}']:+.4f} "
              f"[{st[f'rho_{name}_lo']:+.4f}, {st[f'rho_{name}_hi']:+.4f}]{flag}")
    print(f"  Saved: {reps_file}\n         {runs_file}")

os.makedirs(output_dir, exist_ok=True)
for beta, b_dir in param_dirs(base_dir, "beta"):
    for N_val, N_dir in param_dirs(b_dir, "N"):
        N = int(N_val)
        print("\n" + "=" * 40 + f"\nbeta = {beta:g} | N = {N}")
        for alpha, a_dir in param_dirs(N_dir, "alpha"):
            process_point(beta, N, alpha, a_dir)

print()
build_summary()
print("\nDONE")