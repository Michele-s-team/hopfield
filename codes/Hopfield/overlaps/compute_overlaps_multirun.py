```python
#!/usr/bin/env python3
"""
For each selected beta{beta} / N{N} / alpha_* / run_* directory:
  - reads patterns/patterns_r{r}.csv
  - reads spins/spins_r{r}.csv
  - computes the bit-safe overlap of every sweep with every pattern
  - saves to run_*/overlaps/overlaps_r{r}.csv

Output DataFrame columns: sweep | m_0 | m_1 | ... | m_{p-1}

Existing files are skipped (set SKIP_EXISTING = False to overwrite).
"""

from pathlib import Path
import pandas as pd
import numpy as np
import re

# ============================================================
# CONFIGURATION
# ============================================================

root_dir = Path("../../../results/Hopfield/indep/bits/")

ALPHA_SELECTION = None
SKIP_EXISTING = True

print(f"[INFO] cwd      : {Path.cwd()}")
print(f"[INFO] root_dir : {root_dir.resolve()}")


# ============================================================
# HELPERS
# ============================================================

def extract_r(name: str):
    m = re.search(r"_r(\d+)\.csv$", name)
    return int(m.group(1)) if m else None


# ============================================================
# VECTORIZED BIT-SAFE OVERLAP
# ============================================================

_POPCOUNT_TABLE8 = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)


def popcount64(arr_u64: np.ndarray) -> np.ndarray:
    b = arr_u64.view(np.uint8).reshape(arr_u64.shape + (8,))
    return _POPCOUNT_TABLE8[b].sum(axis=-1, dtype=np.int64)


def overlap_matrix(
    spins_arr: np.ndarray,
    patterns_arr: np.ndarray,
    N: int
) -> np.ndarray:

    n_full = N // 64
    remainder = N % 64

    n_sweeps = spins_arr.shape[0]
    n_patterns = patterns_arr.shape[0]

    corr = np.zeros(
        (n_sweeps, n_patterns),
        dtype=np.int64
    )

    for b in range(n_full):
        xor = np.bitwise_xor.outer(
            spins_arr[:, b],
            patterns_arr[:, b]
        )
        corr += 64 - 2 * popcount64(xor)

    if remainder:
        mask = np.uint64((1 << remainder) - 1)

        xor = (
            np.bitwise_xor.outer(
                spins_arr[:, n_full],
                patterns_arr[:, n_full]
            ) & mask
        )

        corr += remainder - 2 * popcount64(xor)

    return corr / N


# ============================================================
# CSV READING
# ============================================================

def read_blocks_csv(path: Path):

    df = pd.read_csv(path, dtype=str)

    id_col = df.columns[0]
    block_cols = [c for c in df.columns if c != id_col]

    ids = df[id_col].astype(np.int64).to_numpy()
    block_arr = df[block_cols].to_numpy(dtype=np.uint64)

    return ids, block_arr


# ============================================================
# RESOLVE BETA DIRECTORIES
# ============================================================

ALL_BETA_DIRS = sorted(
    root_dir.glob("beta*"),
    key=lambda p: float(p.name.replace("beta", ""))
)

print(f"\n[INFO] {len(ALL_BETA_DIRS)} beta folder(s) found:")

for d in ALL_BETA_DIRS:
    print(f"  {d.name}")


# ============================================================
# MAIN LOOP
# ============================================================

for beta_dir in ALL_BETA_DIRS:

    beta_str = beta_dir.name.replace("beta", "")

    N_dirs = sorted(
        beta_dir.glob("N*"),
        key=lambda p: int(re.search(r"N(\d+)$", p.name).group(1))
    )

    for N_dir in N_dirs:

        m_N = re.search(r"N(\d+)$", N_dir.name)

        if not m_N:
            continue

        N = int(m_N.group(1))

        alpha_dirs = sorted(
            N_dir.glob("alpha_*"),
            key=lambda p: float(p.name.split("_")[1])
        )

        if ALPHA_SELECTION is not None:
            alpha_dirs = [
                d for d in alpha_dirs
                if float(d.name.split("_")[1]) in ALPHA_SELECTION
            ]

        for alpha_dir in alpha_dirs:

            alpha = float(alpha_dir.name.split("_")[1])

            run_dirs = sorted(
                alpha_dir.glob("run_*"),
                key=lambda p: int(p.name.split("_")[1])
            )

            if not run_dirs:
                print(f"\n[SKIP] {alpha_dir}: no run_* folder found")
                continue

            for run_dir in run_dirs:

                pattern_dir = run_dir / "patterns"
                spin_dir = run_dir / "spins"

                if not pattern_dir.exists() or not spin_dir.exists():
                    print(f"\n[SKIP] {run_dir}: missing patterns/ or spins/")
                    continue

                pattern_map = {}

                for pf in pattern_dir.glob("patterns_r*.csv"):
                    r = extract_r(pf.name)

                    if r is not None:
                        pattern_map[r] = pf

                out_dir = run_dir / "overlaps"
                out_dir.mkdir(parents=True, exist_ok=True)

                print(
                    f"\n[BETA] {beta_str} "
                    f"N={N} alpha={alpha:.4f} "
                    f"{run_dir.name}"
                )

                for spin_file in sorted(spin_dir.glob("spins_r*.csv")):

                    r = extract_r(spin_file.name)

                    if r is None or r not in pattern_map:
                        continue

                    pattern_file = pattern_map[r]
                    out_file = out_dir / f"overlaps_r{r}.csv"

                    if SKIP_EXISTING and out_file.exists():
                        print(f"  r={r} ... skipped")
                        continue

                    print(f"  r={r}", end=" ... ", flush=True)

                    sweep_ids, spins_arr = read_blocks_csv(spin_file)
                    _, patterns_arr = read_blocks_csv(pattern_file)

                    M = overlap_matrix(
                        spins_arr,
                        patterns_arr,
                        N
                    )

                    n_sweeps, n_patterns = M.shape

                    cols = (
                        ["sweep"]
                        + [f"m_{i}" for i in range(n_patterns)]
                    )

                    df = pd.DataFrame(
                        np.column_stack([sweep_ids, M]),
                        columns=cols
                    )

                    df["sweep"] = df["sweep"].astype(int)

                    df.to_csv(out_file, index=False)

                    print(
                        f"saved ({n_sweeps} sweeps "
                        f"x {n_patterns} patterns)"
                    )
```