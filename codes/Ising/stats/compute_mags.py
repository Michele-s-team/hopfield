import numpy as np
import glob
import os
import re
import pandas as pd

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
METHOD     = "nobits"                      # puis "bits"
base_dir   = f"../../results/Ising/{METHOD}"
output_dir = f"../../results/Ising/{METHOD}/moments"
os.makedirs(output_dir, exist_ok=True)

C_WINDOW = 6.0     # critère de Sokal : W >= C_WINDOW * tau(W)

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

# ─────────────────────────────────────────────
# TEMPS DE CORRELATION (une fois par T)
# ─────────────────────────────────────────────
def mean_acf(series):
    """
    series : (n_t, R) -> autocorrélation normalisée, moyennée sur les R réplicas.
    On moyenne les covariances C(t) puis on normalise par C(0) moyen.
    """
    x = series - series.mean(axis=0, keepdims=True)
    n = x.shape[0]
    f = np.fft.rfft(x, 2 * n, axis=0)
    C = np.fft.irfft(f * np.conj(f), axis=0)[:n]
    C = C.mean(axis=1) / n                      # estimateur biaisé (1/n)
    if C[0] <= 0:
        return None
    return C / C[0]

def tau_int_sokal(rho, c=C_WINDOW):
    """
    tau(W) = 1/2 + sum_{t=1}^{W} rho(t).
    W = plus petit lag tel que W >= c * tau(W).
    Retourne (tau, W, test_ok).
    """
    n = len(rho)
    tau_w = np.cumsum(rho) - 0.5
    lags = np.arange(n)
    ok = np.where(lags >= c * tau_w)[0]
    if len(ok) == 0:
        return max(tau_w[-1], 0.5), n - 1, False   # fenêtre jamais atteinte
    W = int(ok[0])
    return max(tau_w[W], 0.5), W, True

def tau_for_T(series):
    rho = mean_acf(series)
    if rho is None:                      # série constante (ex. T très bas)
        return 0.5, 0, False
    return tau_int_sokal(rho)

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
N_dirs = sorted(glob.glob(os.path.join(base_dir, "N*")),
                key=lambda x: int(re.search(r"N(\d+)$", os.path.basename(x)).group(1)))

for N_dir in N_dirs:
    N = int(re.search(r"N(\d+)$", os.path.basename(N_dir)).group(1))
    print("\n" + "=" * 40 + f"\nN = {N}")

    out_N_dir = os.path.join(output_dir, f"N{N}")
    os.makedirs(out_N_dir, exist_ok=True)

    for T_dir in sorted(glob.glob(os.path.join(N_dir, "T_*")), reverse=True):
        T_match = re.search(r"T_([0-9.]+)", os.path.basename(T_dir))
        if not T_match:
            print(f"Warning: could not extract T from {T_dir}")
            continue
        T = T_match.group(1)
        out_file = os.path.join(out_N_dir, f"T{T}.csv")

        if os.path.exists(out_file):
            try:
                if not pd.read_csv(out_file).empty:
                    print(f"\nT = {T} - already done, skipped")
                    continue
            except Exception:
                pass
            os.remove(out_file)

        print(f"\nProcessing T = {T}...")

        spin_files = sorted(
            os.path.join(root, f)
            for root, _, files in os.walk(T_dir)
            for f in files if f.startswith("spins_r") and f.endswith(".csv"))
        if not spin_files:
            print("  Warning: no spin files, skipping")
            continue

        # ── 1) chargement unique + test NaN ──
        reps, sweeps_ref, bad = [], None, False
        for f in spin_files:
            sw, blocks = load_blocks(f)
            if blocks is None:
                bad = True; break
            m = magnetization_from_blocks(blocks, N)
            if np.isnan(m).any():
                print(f"  ERROR: NaN in {os.path.basename(f)}")
                bad = True; break
            r = int(re.search(r"r(\d+)", os.path.basename(f)).group(1)) \
                if re.search(r"r(\d+)", os.path.basename(f)) else -1
            reps.append((r, m))
            if sweeps_ref is None:
                sweeps_ref = sw
        if bad:
            print(f"  Skipping ALL realizations for T={T} (corrupted data)")
            continue

        n_t = min(len(m) for _, m in reps)
        M = np.stack([m[:n_t] for _, m in reps], axis=1)       # (n_t, R)
        R = M.shape[1]
        dt = float(np.median(np.diff(sweeps_ref[:n_t]))) if n_t > 1 else 1.0

        # ── 2) tau_int : UNE FOIS par T, ACF moyennée sur les réplicas ──
        tau, W, ok = {}, {}, {}
        for name, S in (("m1", M), ("m2", M**2), ("m4", M**4)):
            tau[name], W[name], ok[name] = tau_for_T(S)

        print(f"  n_mesures = {n_t}, pas = {dt:g} sweeps, R = {R}")
        for name in ("m1", "m2", "m4"):
            print(f"  [{name}] tau_int = {tau[name]:.2f} mesures "
                  f"({tau[name]*dt:.0f} sweeps) | W = {W[name]} "
                  f"({W[name]*dt:.0f} sweeps) | "
                  f"test W >= {C_WINDOW:g}*tau : {'OK' if ok[name] else 'ECHEC'}"
                  f" | n_eff = {n_t/(2*tau[name]):.1f}")

        # ── 3) moments par réplica, erreur corrigée par tau_int ──
        data = []
        for (r, _), col in zip(reps, range(R)):
            m = M[:, col]
            row = {"r": r}
            for name, x in (("m1", m), ("m2", m**2), ("m4", m**4)):
                n_eff = n_t / (2 * tau[name])
                row[name] = np.mean(x)
                row["d" + name] = (np.std(x, ddof=1) / np.sqrt(n_eff)
                                   if n_t > 1 else 0.0)
            data.append(row)

        def err(x):
            return np.std(x, ddof=1) / np.sqrt(R) if R > 1 else 0.0

        mean_row = {"r": "mean"}
        for name in ("m1", "m2", "m4"):
            vals = [d[name] for d in data]
            mean_row[name] = np.mean(vals)
            mean_row["d" + name] = err(vals)          # erreur entre réplicas
        for name in ("m1", "m2", "m4"):
            mean_row[f"tau_{name}"]    = tau[name]    # en mesures
            mean_row[f"tau_{name}_sw"] = tau[name] * dt
            mean_row[f"W_{name}"]      = W[name]
            mean_row[f"Wok_{name}"]    = int(ok[name])
            mean_row[f"neff_{name}"]   = n_t / (2 * tau[name])

        df = pd.DataFrame([mean_row] + data)
        df.to_csv(out_file, index=False)
        print(f"  Saved: {out_file}")

print("\nDONE")
