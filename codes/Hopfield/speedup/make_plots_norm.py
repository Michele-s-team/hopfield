"""
Paramètres et préparation des données (temps par sweep).
Ce fichier ne se lance pas : il est importé par make_plots.py.
"""
import io
import os
import sys

import numpy as np
import pandas as pd

# ===========================================================================
# PARAMÈTRES
# ===========================================================================

# Fichiers
DEFAULT_INIT_CSV = "init_times.csv"
SUMMARY_NAME = "summary.csv"

rho_def = 0.5
alpha_def=0.1
beta_def=10

DEFAULT_ALPHA_LIST = [0.01, 0.05, 0.1, 0.15, 0.3, 0.5, 0.75]
alpha_list = list(DEFAULT_ALPHA_LIST)

# Figure 1 : grilles "best method" (une par beta ; BETAS_1 = None -> tous)
N_1, BETAS_1, RHO_MIN_1, RHO_MAX_1 = 28*28, None, 0.5, 1
# Figure 3 : speed-up vs beta, une courbe par alpha (None -> tous)
N_3, RHO_3, ALPHAS_3 = 28*28, rho_def, alpha_list
# Figure 6 : speed-up vs rho, une courbe par alpha (None -> tous)
N_6, BETA_6, ALPHAS_6 = 28*28, beta_def, alpha_list
# Figure 7 : temps vs non-voisins
N_7, ALPHA_7, BETA_7 = 28*28, alpha_def, beta_def
# Figure 8 : speed-up vs beta, une courbe par N (None -> tous)
RHO_8, ALPHA_8, NS_8 = rho_def, alpha_def, None

BETA_MEAN_MIN = 1.0

# Cartes : une par couple de paramètres, les deux autres fixés à ces valeurs
HEATMAP_FIXED = {"N": 28*28, "rho": rho_def, "alpha": alpha_def, "beta": beta_def}

# Style
COL_W = 3.4
TIME_UNIT = "s"
PRETTY = {"rho": r"$\rho$", "alpha": r"$\alpha$", "beta": r"$\beta$", "N": r"$N$"}
C_OV, C_NE, BG_OV, BG_NE = "#0072B2", "#B40101", "#d9e8f4", "#f9cfcf"
C_LINE, C_ALT = "#0072B2", "#D55E00"

# Structure des données
STAT = AGG = "median"
SWEEPS_PER_TIMING = 1  # les temps sont déjà divisés par n_sweeps
INIT_KEYS = ["N", "rho", "alpha", "P", "k_eff"]
CELL_KEYS = ["N", "rho", "alpha", "P", "beta", "k_eff"]
KINDS = ("indep", "shared")
METHODS = ("bitwise",) + KINDS


# ===========================================================================
# DONNÉES
# ===========================================================================

def time_cols(m):
    base = "t_bitwise" if m == "bitwise" else f"t_classic_{m}"
    return f"{base}_overlaps_{STAT}", f"{base}_neighbors_{STAT}"


def prefix(m):
    return "bitwise" if m == "bitwise" else f"classic_{m}"


def read_csv_safe(path):
    """Ignore a last line still being written by the job."""
    with open(path) as f:
        text = f.read()
    return pd.read_csv(io.StringIO(text[:text.rfind("\n") + 1]))


def subtract_init_times(df_run, df_init, tcols):
    req = INIT_KEYS + tcols
    for label, frame in (("run", df_run), ("init", df_init)):
        missing = [c for c in req if c not in frame.columns]
        if missing:
            sys.exit(f"Missing columns in {label} file: {missing}")

    run_w, init_w = df_run.copy(), df_init[req].copy()
    for frame in (run_w, init_w):
        frame["_rho_key"] = frame["rho"].astype(float).round(9)
        frame["_alpha_key"] = frame["alpha"].astype(float).round(9)
    keys = ["_rho_key" if k == "rho" else "_alpha_key" if k == "alpha" else k for k in INIT_KEYS]

    if init_w.duplicated(subset=keys).any():
        sys.exit(f"Found {int(init_w.duplicated(subset=keys).sum())} duplicate rows in init file on {INIT_KEYS}")

    merged = run_w.merge(init_w[keys + tcols], on=keys, how="left", validate="many_to_one", suffixes=("", "_init"))
    n_missing = int(merged[f"{tcols[0]}_init"].isna().sum())
    if n_missing:
        print(f"  [warn] {n_missing}/{len(merged)} rows without exact init match -> NaN", file=sys.stderr)

    for col in tcols:
        diff = merged[col] - merged[f"{col}_init"]
        if (n_neg := int((diff < 0).sum())):
            print(f"  [warn] {col}: {n_neg} negative (total - init) values excluded (min={diff.min():.4g})", file=sys.stderr)
        merged[col] = diff.where(diff >= 0.0)
    return merged.drop(columns=[f"{c}_init" for c in tcols] + ["_rho_key", "_alpha_key"])


def set_alpha_min_first(alphas, base_list=DEFAULT_ALPHA_LIST):
    """Place le min des alpha disponibles en tête de alpha_list (sans doublon)."""
    global alpha_list
    s = pd.Series(list(alphas), dtype=float).dropna()
    if s.empty:
        alpha_list = list(base_list)
        return alpha_list
    alpha_min = float(s.min())
    rest = [a for a in base_list if not np.isclose(float(a), alpha_min)]
    alpha_list = [alpha_min] + rest
    return alpha_list

def load(paths, init_path):
    """Temps par sweep, une ligne par point (médiane sur les fichiers)."""
    tcols = [c for m in METHODS for c in time_cols(m)]
    init = read_csv_safe(init_path)
    init = init.assign(rho=init.rho.round(6), alpha=init.alpha.round(6))
    frames = []

    for path in paths:
        raw = read_csv_safe(path)
        for c in ("rho", "alpha", "beta"):
            raw[c] = raw[c].astype(float).round(6)
        net = subtract_init_times(raw, init, tcols)
        for c in tcols:
            # Mesuré mais plus court que son init : non comparable.
            net[f"bad_{c}"] = raw[c].notna().to_numpy() & net[c].isna().to_numpy()
            net[c] = net[c] / net["n_sweeps"]
        net["source"] = os.path.basename(path)
        frames.append(net)

    full = pd.concat(frames, ignore_index=True)
    g = full.groupby(CELL_KEYS, as_index=False, sort=True)
    out = g[tcols].median()
    out["N_sweeps"] = full.groupby(CELL_KEYS, sort=True)["n_sweeps"].median().to_numpy()
    bad = g[[f"bad_{c}" for c in tcols]].max()
    out["n_rows"] = g.size()["size"]
    out["sources"] = g["source"].agg(lambda s: "+".join(sorted(set(s))))["source"]

    set_alpha_min_first(full["alpha"])

    return out, bad


def decide(df, bad):
    """Algorithme valide le plus rapide pour chaque méthode."""
    for m in METHODS:
        c_ov, c_ne = time_cols(m)
        ne, ov = df[c_ne], df[c_ov]
        invalid = (bad[f"bad_{c_ne}"] & ne.isna()) | (bad[f"bad_{c_ov}"] & ov.isna())
        ok = (ne.notna() | ov.notna()) & ~invalid
        ov_wins = ov.notna() & (ne.isna() | (ov < ne))
        df[f"method_{prefix(m)}"] = np.where(ok, np.where(ov_wins, "overlaps", "neighbors"), "")
        df[f"t_{prefix(m)}"] = np.fmin(ne, ov).where(ok)

    tb = df[[f"t_{prefix(m)}" for m in METHODS]]
    full = tb.notna().all(axis=1)
    df["best_method"] = ""
    df.loc[full, "best_method"] = tb[full].idxmin(axis=1).str.replace("t_", "")

    for k in KINDS:
        sp = df[f"t_classic_{k}"] / df["t_bitwise"]
        df[f"speedup_{k}"] = sp.where(np.isfinite(sp) & (sp > 0))

    c_ov, c_ne = time_cols("bitwise")
    df["bitwise_neighbors_used"] = df[c_ne].notna() & (df[c_ov].isna() | (df[c_ne] <= df[c_ov]))

    for k in KINDS:
        meth = df[f"method_classic_{k}"]
        df[f"classic_{k}_overlaps_used"] = np.where(meth == "", np.nan, meth == "overlaps")
    return df


def write_summary(df, path):
    order = CELL_KEYS + ["N_sweeps"]
    for m in METHODS:
        order += [f"method_{prefix(m)}", f"t_{prefix(m)}"]
    order += ["best_method", "speedup_indep", "speedup_shared", "n_rows", "sources"]
    df[order].to_csv(path, index=False)
    print(f"  -> {path} ({len(df)} cells)")


