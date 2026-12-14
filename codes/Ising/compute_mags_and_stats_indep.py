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
base_dir   = f"../../results/Ising/indep/{METHOD}"
output_dir = f"../../results/Ising/indep/{METHOD}/moments"
os.makedirs(output_dir, exist_ok=True)

C_WINDOW = 6.0     # critère de Sokal : W >= C_WINDOW * tau(W)
B_BOOT   = 2000    # rééchantillonnages bootstrap (sur les runs)
OBS      = ("m1", "am", "m2", "m4")   # m, |m|, m^2, m^4

# Arborescence attendue :
#   {base_dir}/N{N}/T_{T}/run_{k}/spins/spins_r{r}.csv

# ─────────────────────────────────────────────
# MAGNETIZATION
# ─────────────────────────────────────────────
def magnetization_from_blocks(blocks, N):
    arr = blocks.apply(pd.to_numeric, errors="coerce")
    if arr.isna().any().any():
        bad = arr.isna().any(axis=1).to_numpy()
        m = np.full(len(arr), np.nan)
        ok = ~bad
        if ok.any():
            m[ok] = magnetization_from_blocks(blocks[ok], N)
        return m
    a = arr.to_numpy(dtype=np.uint64).copy()
    remainder = N % 64
    if remainder:
        a[:, N // 64] &= np.uint64((1 << remainder) - 1)
    bits = np.unpackbits(a.view(np.uint8), axis=1)
    return (2.0 * bits.sum(axis=1) - N) / N

def load_blocks(path):
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception as e:
        print(f"    Error reading CSV file {path}: {e}")
        return None, None
    if df.empty or df.shape[1] < 2:
        print(f"    Warning: empty/invalid CSV: {path}")
        return None, None
    try:
        sweep_col = df.iloc[:, 0].astype(int).to_numpy()
        blocks_df = df.iloc[:, 1:]
    except Exception as e:
        print(f"    Error converting data in {path}: {e}")
        return None, None
    return sweep_col, blocks_df

def load_run(run_dir, N):
    """
    Charge toutes les répliques d'un run.
    Retourne ({r: m(t)}, sweeps) ou (None, None) si le run est inutilisable.
    """
    files = sorted(
        os.path.join(root, f)
        for root, _, fs in os.walk(run_dir)
        for f in fs if re.fullmatch(r"spins_r\d+\.csv", f))
    if not files:
        return None, None
    reps, sweeps = {}, None
    for f in files:
        sw, blocks = load_blocks(f)
        if blocks is None:
            return None, None
        m = magnetization_from_blocks(blocks, N)
        if np.isnan(m).any():
            print(f"    NaN in {f}")
            return None, None
        r = int(re.search(r"spins_r(\d+)\.csv", os.path.basename(f)).group(1))
        reps[r] = m
        if sweeps is None:
            sweeps = sw
    return reps, sweeps

# ─────────────────────────────────────────────
# TEMPS DE CORRELATION (une fois par T)
# ─────────────────────────────────────────────
def mean_acf(series):
    """
    series : (n_t, n_series) -> autocorrélation normalisée, moyennée sur toutes
    les séries (répliques de tous les runs, qui sont des copies i.i.d.).
    """
    x = series - series.mean(axis=0, keepdims=True)
    n = x.shape[0]
    f = np.fft.rfft(x, 2 * n, axis=0)
    C = np.fft.irfft(f * np.conj(f), axis=0)[:n]
    C = C.mean(axis=1) / n
    if C[0] <= 0:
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

def tau_for_T(series):
    rho = mean_acf(series)
    if rho is None:                      # série constante (ex. T très bas)
        return 0.5, 0, False
    return tau_int_sokal(rho)

# ─────────────────────────────────────────────
# TEST D'INDEPENDANCE DES REPLIQUES : V / V0 et rho
#   Ne dépend, pour chaque run k, que de xbar_k (moyenne sur les répliques)
#   et s2_k (variance entre répliques) : tout se refait depuis le fichier "runs".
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
    """Une ligne de stats pour un T, calculée à partir du fichier 'runs' (R lignes)."""
    d = pd.read_csv(path)
    R, n = len(d), int(d["n_rep"].iloc[0])
    dt = float(d["dt"].iloc[0])
    st = {"N": int(d["N"].iloc[0]), "T": float(d["T"].iloc[0]),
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
summary_path = os.path.join(output_dir, "rho_vs_T.csv")   # UN fichier : 1 ligne par (N, T)

def runs_file_is_valid(path):
    if not os.path.exists(path):
        return False
    try:
        d = pd.read_csv(path)
        return (not d.empty) and all(c in d.columns for c in ("n_rep", "tau_am", "s2_am"))
    except Exception:
        return False

def build_summary():
    """Résumé tous N / tous T, reconstruit depuis les fichiers 'runs'. Aucun recalcul lourd."""
    rows = []
    for p in sorted(glob.glob(os.path.join(output_dir, "N*", "T*_runs.csv"))):
        try:
            rows.append(stats_from_runs_file(p))
        except Exception as e:
            print(f"  Warning: cannot read {p}: {e}")
    if not rows:
        print("No *_runs.csv found, summary not written")
        return
    pd.DataFrame(rows).sort_values(["N", "T"]).to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}  ({len(rows)} points)")

N_dirs = sorted(glob.glob(os.path.join(base_dir, "N*")),
                key=lambda x: int(re.search(r"N(\d+)$", os.path.basename(x)).group(1))
                if re.search(r"N(\d+)$", os.path.basename(x)) else 0)

for N_dir in N_dirs:
    m_N = re.search(r"N(\d+)$", os.path.basename(N_dir))
    if not m_N:
        continue                                  # ignore le dossier "moments"
    N = int(m_N.group(1))
    print("\n" + "=" * 40 + f"\nN = {N}")

    out_N_dir = os.path.join(output_dir, f"N{N}")
    os.makedirs(out_N_dir, exist_ok=True)

    for T_dir in sorted(glob.glob(os.path.join(N_dir, "T_*")), reverse=True):
        T_match = re.search(r"T_([0-9.]+)", os.path.basename(T_dir))
        if not T_match:
            print(f"Warning: could not extract T from {T_dir}")
            continue
        T = T_match.group(1)
        reps_file = os.path.join(out_N_dir, f"T{T}.csv")        # toutes les répliques, tous les runs
        runs_file = os.path.join(out_N_dir, f"T{T}_runs.csv")   # une ligne par run (R lignes)

        # Reprise : d'après les fichiers de CE T uniquement
        if os.path.exists(reps_file) and runs_file_is_valid(runs_file):
            print(f"\nT = {T} - already done, skipped")
            continue

        print(f"\nProcessing T = {T}...")

        # ── 1) chargement des runs ──
        runs, sweeps_ref = {}, None
        for rd in glob.glob(os.path.join(T_dir, "run_*")):
            mk = re.search(r"run_(\d+)$", rd)
            if not mk:
                continue
            k = int(mk.group(1))
            reps, sw = load_run(rd, N)
            if reps is None:
                print(f"  run {k}: unusable, dropped")
                continue
            runs[k] = reps
            if sweeps_ref is None:
                sweeps_ref = sw
        if len(runs) < 2:
            print(f"  Warning: {len(runs)} usable run(s), skipping T={T}")
            continue

        # runs incomplets (encore en cours d'écriture) : on garde la longueur modale
        n_ts = {k: min(len(m) for m in d.values()) for k, d in runs.items()}
        n_t = Counter(n_ts.values()).most_common(1)[0][0]
        for k in [k for k, v in n_ts.items() if v != n_t]:
            print(f"  run {k}: {n_ts[k]} mesures au lieu de {n_t}, dropped")
            del runs[k]
        if len(runs) < 2:
            print(f"  Warning: fewer than 2 complete runs, skipping T={T}")
            continue

        # répliques communes à tous les runs
        reps_all = [set(d) for d in runs.values()]
        reps = sorted(set.intersection(*reps_all))
        if any(len(s) != len(reps) for s in reps_all):
            print("  Warning: different replica sets across runs, using the common ones")
        ks = sorted(runs)
        R, nrep = len(ks), len(reps)
        dt = float(np.median(np.diff(sweeps_ref[:n_t]))) if n_t > 1 else 1.0

        # M[k, r, t]
        M = np.stack([[runs[k][r][:n_t] for r in reps] for k in ks])
        series = {"m1": M, "am": np.abs(M), "m2": M**2, "m4": M**4}

        print(f"  R = {R} runs, {nrep} répliques/run, n_mesures = {n_t}, pas = {dt:g} sweeps")

        # ── 2) tau_int : UNE FOIS par T, ACF moyennée sur tous les runs et répliques ──
        tau, W, ok = {}, {}, {}
        for name in OBS:
            S = series[name].transpose(2, 0, 1).reshape(n_t, R * nrep)
            tau[name], W[name], ok[name] = tau_for_T(S)
            print(f"  [{name}] tau_int = {tau[name]:.2f} mesures "
                  f"({tau[name]*dt:.0f} sweeps) | W = {W[name]} | "
                  f"test W >= {C_WINDOW:g}*tau : {'OK' if ok[name] else 'ECHEC'}")

        # ── 3) X[k, r] = moyenne temporelle par run et par réplique ──
        X, dX = {}, {}
        for name in OBS:
            n_eff = n_t / (2 * tau[name])
            X[name]  = series[name].mean(axis=2)                              # (R, nrep)
            dX[name] = (series[name].std(axis=2, ddof=1) / np.sqrt(n_eff)
                        if n_t > 1 else np.zeros((R, nrep)))

        # ── 4) FICHIER 1 : toutes les répliques de tous les runs (R x nrep lignes) ──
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

        # ── 5) FICHIER 2 : moyenné par run (R lignes) ──
        #   <name>          = X̄_k : moyenne sur les répliques du run
        #   s2_<name>       = s²_k : variance entre répliques du run
        #   err_rep_<name>  = s_k / sqrt(nrep) : erreur entre répliques (suppose répliques indépendantes)
        #   tau_*, W_*, Wok_* : constants sur le fichier (calculés une fois par T)
        rows_run = []
        for ik, k in enumerate(ks):
            row = {"run": k, "N": N, "T": float(T), "n_rep": nrep, "n_t": n_t, "dt": dt}
            for name in OBS:
                x = X[name][ik]
                row[name]               = x.mean()
                row[f"s2_{name}"]       = x.var(ddof=1)
                row[f"err_rep_{name}"]  = x.std(ddof=1) / np.sqrt(nrep)
            for name in OBS:
                row[f"tau_{name}"] = tau[name]
                row[f"W_{name}"]   = W[name]
                row[f"Wok_{name}"] = int(ok[name])
            rows_run.append(row)
        tmp = runs_file + ".tmp"                       # écrit EN DERNIER : s'il existe, ce T est fini
        pd.DataFrame(rows_run).to_csv(tmp, index=False)
        os.replace(tmp, runs_file)

        # ── 6) affichage : moments, erreurs entre runs, test d'indépendance ──
        st = stats_from_runs_file(runs_file)
        print("  moments (± erreur entre runs) :")
        for name in OBS:
            print(f"    <{name:>2}> = {st[f'mean_{name}']:+.5f} ± {st[f'err_{name}']:.5f}")
        for name in OBS:
            flag = "  [DEGENERE: répliques identiques]" if st[f"degenerate_{name}"] else ""
            print(f"  [{name}] V/V0 = {st[f'VV0_{name}']:.3f} | rho = {st[f'rho_{name}']:+.4f} "
                  f"[{st[f'rho_{name}_lo']:+.4f}, {st[f'rho_{name}_hi']:+.4f}]{flag}")
        print(f"  Saved: {reps_file}\n         {runs_file}")

# Résumé global (1 ligne par N, T), reconstruit depuis les fichiers "runs"
print()
build_summary()
print("\nDONE")