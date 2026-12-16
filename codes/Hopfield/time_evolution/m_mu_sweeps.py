#!/usr/bin/env python3

import re
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import mplcursors
import os


# ============================================================
# UTIL
# ============================================================

def extract_r(name):
    m = re.search(r"_r(\d+)\.csv$", name)
    return int(m.group(1)) if m else None


def extract_N(name: str):
    m = re.search(r"N(\d+)", name)
    return int(m.group(1)) if m else None


def fix_sweeps(sweeps):
    sweeps_plot = sweeps.copy().astype(float)
    if sweeps_plot[0] == 0 and len(sweeps_plot) > 1:
        sweeps_plot[0] = sweeps_plot[1] / 2.0
    return sweeps_plot

# ============================================================
# LOAD OVERLAPS FROM PRECOMPUTED CSV
# ============================================================

def load_overlaps(overlap_file):
    df = pd.read_csv(overlap_file)
    sweeps = df["sweep"].to_numpy(dtype=int)
    m_cols = [c for c in df.columns if c.startswith("m_")]
    overlaps = df[m_cols].to_numpy(dtype=float)
    return sweeps, overlaps


# ============================================================
# FIND BETA DIRECTORY (handles different beta formats)
# ============================================================

def find_beta_dir(parent_dir, beta):
    """
    Find the beta directory regardless of formatting (beta5.0, beta5.000000, etc.)
    """
    # Try exact match first
    exact_path = parent_dir / f"beta{beta}"
    if exact_path.exists() and exact_path.is_dir():
        return exact_path
    
    # Try with different decimal formats
    beta_strs = [
        f"beta{beta:.6f}",  # beta5.000000
        f"beta{beta:.5f}",  # beta5.00000
        f"beta{beta:.4f}",  # beta5.0000
        f"beta{beta:.3f}",  # beta5.000
        f"beta{beta:.2f}",  # beta5.00
        f"beta{beta:.1f}",  # beta5.0
        f"beta{beta:.0f}",  # beta5
        f"beta{beta}",      # beta5.0
    ]
    
    # Remove duplicates while preserving order
    beta_strs = list(dict.fromkeys(beta_strs))
    
    for beta_str in beta_strs:
        path = parent_dir / beta_str
        if path.exists() and path.is_dir():
            return path
    
    # If nothing found, try to find any beta* directory
    beta_dirs = sorted([d for d in parent_dir.glob("beta*") if d.is_dir()])
    if beta_dirs:
        # Try to parse the beta value from the directory name
        for d in beta_dirs:
            try:
                # Extract number from betaX.XXX
                match = re.search(r"beta([\d.]+)", d.name)
                if match:
                    found_beta = float(match.group(1))
                    if abs(found_beta - beta) < 1e-6:  # Close enough
                        return d
            except:
                continue
        
        # If we can't match, return the first one as a guess
        print(f"  Could not find exact beta={beta}, using {beta_dirs[0].name} as fallback")
        return beta_dirs[0]
    
    return None

# ============================================================
# FIND OVERLAPS DIRECTORY
# ============================================================

def find_overlaps_dir(alpha_dir, N, beta):
    """
    Find the overlaps directory with the correct path structure.
    """
    # Build the path: alpha/N/beta/overlaps/
    N_dir = alpha_dir / f"N{N}"
    if not N_dir.exists():
        return None
    
    beta_dir = find_beta_dir(N_dir, beta)
    if beta_dir is None:
        return None
    
    # Try overlaps directory
    overlaps_dir = beta_dir / "overlaps"
    if overlaps_dir.exists() and overlaps_dir.is_dir():
        return overlaps_dir
    
    # If no overlaps subdirectory, the files might be directly in beta_dir
    overlap_files = list(beta_dir.glob(f"overlaps_N{N}_beta*.csv"))
    if overlap_files:
        return beta_dir
    
    return None

# ============================================================
# PROCESS ONE ALPHA
# ============================================================

def process_alpha(alpha_dir, N, beta):
    """
    Process all overlap files for a given alpha directory.
    """
    # Find the overlaps directory
    overlaps_dir = find_overlaps_dir(alpha_dir, N, beta)
    
    if overlaps_dir is None:
        return None, None, None

    # Try to find overlap files with flexible beta pattern
    overlap_files = sorted(overlaps_dir.glob(f"overlaps_N{N}_beta*_r*.csv"))
    if not overlap_files:
        overlap_files = sorted(overlaps_dir.glob(f"*overlaps*.csv"))
    
    if not overlap_files:
        return None, None, None

    curves = []
    sweeps = None

    for ofile in overlap_files:
        sw, ov = load_overlaps(ofile)
        curve = np.max(np.abs(ov), axis=1)
        curves.append(curve)
        if sweeps is None:
            sweeps = sw

    min_len = min(len(c) for c in curves)
    curves = np.array([c[:min_len] for c in curves])

    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0) / np.sqrt(len(curves))

    return sweeps[:min_len], mean_curve, std_curve

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ============================================================
    # PATH STRUCTURE: alpha_*/N1024/beta5.000000/overlaps/
    # ============================================================
    
    root_dir = Path("../results/Hopfield/")  # Base directory
    output_dir = root_dir / "figures"
    output_dir.mkdir(exist_ok=True)

    # Get all alpha directories
    ALL_ALPHA_DIRS = sorted(root_dir.glob("alpha_*"))

    ALPHA_SELECTION = list(range(1, 19))

    alpha_dirs = [
        ALL_ALPHA_DIRS[i - 1]
        for i in ALPHA_SELECTION
        if 1 <= i <= len(ALL_ALPHA_DIRS)
    ]

    print("\nSelected alpha folders:")
    for d in alpha_dirs:
        print(" ", d.name)

    # ============================================================
    # DETECT N AND BETA FROM THE FIRST ALPHA DIRECTORY
    # ============================================================
    
    first_alpha = alpha_dirs[0]
    
    # Look for N directories inside the first alpha
    N_dirs = sorted([d for d in first_alpha.glob("N*") if d.is_dir()])
    if not N_dirs:
        raise ValueError(f"No N directories found in {first_alpha}")
    
    # Use the first N directory
    first_N_dir = N_dirs[0]
    N_label = first_N_dir.name.replace("N", "")
    N = int(N_label)
    
    # Look for beta directories inside the first N directory
    beta_dirs = sorted([d for d in first_N_dir.glob("beta*") if d.is_dir()])
    if not beta_dirs:
        raise ValueError(f"No beta directories found in {first_N_dir}")
    
    # Use the first beta directory
    first_beta_dir = beta_dirs[0]
    beta_label = first_beta_dir.name.replace("beta", "")
    beta = float(beta_label)

    print(f"\nDetected: N={N}, beta={beta}")
    print(f"Beta folder format: {first_beta_dir.name}")
    print(f"Path structure: alpha_*/N{N}/beta*/overlaps/")

    # ============================================================
    # DEBUG: Show the actual path for first alpha
    # ============================================================
    
    print("\n" + "="*60)
    print("DEBUG: Checking path structure")
    print("="*60)
    test_alpha = alpha_dirs[0]
    print(f"Testing with: {test_alpha}")
    test_N_dir = test_alpha / f"N{N}"
    print(f"  N dir exists: {test_N_dir.exists()} -> {test_N_dir}")
    if test_N_dir.exists():
        test_beta_dir = find_beta_dir(test_N_dir, beta)
        print(f"  Beta dir found: {test_beta_dir}")
        if test_beta_dir:
            test_overlaps = test_beta_dir / "overlaps"
            print(f"  Overlaps dir exists: {test_overlaps.exists()} -> {test_overlaps}")
            if test_overlaps.exists():
                test_files = list(test_overlaps.glob(f"overlaps_N{N}_beta*_r*.csv"))
                print(f"  Found {len(test_files)} overlap files")
                if test_files:
                    print(f"  Example: {test_files[0].name}")
    print("="*60 + "\n")

    # ============================================================
    # PLOT 1 : Mean overlap for all alpha values
    # ============================================================

    plt.figure(figsize=(8, 5))
    results = {}

    final_overlaps = []
    final_stds = []
    alphas_phase = []

    for i, alpha_dir in enumerate(alpha_dirs, start=1):

        alpha = float(alpha_dir.name.split("_")[1])

        sweeps, mean_curve, std_curve = process_alpha(alpha_dir, N, beta)
        if sweeps is None:
            print(f"  No data for alpha={alpha:.3f}, skipping...")
            continue

        print(f"  Processed alpha={alpha:.3f}")
        results[alpha] = (sweeps, mean_curve, std_curve)

        final_overlaps.append(mean_curve[-1])
        final_stds.append(std_curve[-1])
        alphas_phase.append(alpha)

        sweeps_plot = fix_sweeps(sweeps)

        plt.plot(sweeps_plot, mean_curve, label=f"α = {alpha:.3f}")
        plt.fill_between(sweeps_plot, mean_curve-std_curve, mean_curve+std_curve, alpha=0.2)

    plt.xscale("log")
    plt.xlabel("Number of sweeps (log scale)", fontsize=12)
    plt.ylabel("Mean overlap", fontsize=12)
    plt.title(f"Mean overlap vs sweeps - N={N_label}, β={beta_label}", fontsize=14)
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)

    fig1_path = output_dir / f"mean_overlap_N{N_label}_beta{beta_label}.png"
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Figure 1 saved: {fig1_path}")

    # ============================================================
    # PLOT 4 : Phase diagram (final overlap vs alpha)
    # ============================================================

    plt.figure(figsize=(7,4))

    alphas_phase = np.array(alphas_phase)
    final_overlaps = np.array(final_overlaps)
    final_stds = np.array(final_stds)

    order = np.argsort(alphas_phase)
    plt.errorbar(alphas_phase[order], final_overlaps[order], yerr=final_stds[order], fmt="o-", 
                 capsize=3, capthick=1, markersize=6)

    plt.xlabel(r"$\alpha$ (storage capacity)", fontsize=12)
    plt.ylabel("Final overlap", fontsize=12)
    plt.title(f"Phase diagram - N={N_label}, β={beta_label}", fontsize=14)
    plt.grid(True, alpha=0.3)

    fig4_path = output_dir / f"phase_diagram_N{N_label}_beta{beta_label}.png"
    plt.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Figure 4 saved: {fig4_path}")

    # ============================================================
    # Single run analysis (using a specific alpha and run)
    # ============================================================

    n_alpha = 2
    alpha_dir = ALL_ALPHA_DIRS[n_alpha]
    
    # Find the overlaps directory
    overlaps_dir = find_overlaps_dir(alpha_dir, N, beta)

    if overlaps_dir is None:
        print(f"Could not find overlaps directory for {alpha_dir}")
        print("Skipping single run analysis...")
    else:
        r_target = 16

        # Try to find the file with flexible beta pattern
        ofile_pattern = f"overlaps_N{N}_beta*_r{r_target}.csv"
        ofiles = list(overlaps_dir.glob(ofile_pattern))
        
        if not ofiles:
            print(f"File not found: overlaps_N{N}_beta*_r{r_target}.csv")
            print("Skipping single run analysis...")
        else:
            ofile = ofiles[0]
            sweeps, overlaps = load_overlaps(ofile)
            sweeps_plot = fix_sweeps(sweeps)

            # ============================================================
            # PLOT 2 : All mu components for a single run
            # ============================================================

            plt.figure(figsize=(10, 6))
            for mu in range(overlaps.shape[1]):
                plt.plot(sweeps_plot, overlaps[:, mu], linewidth=0.8, alpha=0.7)
            
            plt.xlabel("Number of sweeps", fontsize=12)
            plt.ylabel("Overlap q_μ", fontsize=12)
            plt.title(f"All overlap components - N={N_label}, β={beta_label}, r={r_target}", fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend([f"μ={i}" for i in range(overlaps.shape[1])], loc="best", ncol=4, fontsize=8)

            fig2_path = output_dir / f"mmu_single_N{N_label}_beta{beta_label}.png"
            plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
            plt.show()
            print(f"Figure 2 saved: {fig2_path}")

            # ============================================================
            # PLOT 5 : Heatmap of overlaps
            # ============================================================

            plt.figure(figsize=(10, 6))
            im = plt.imshow(overlaps.T, aspect="auto", origin="lower", cmap="viridis")
            plt.colorbar(im, label="Overlap q_μ")
            plt.xlabel("Sweeps", fontsize=12)
            plt.ylabel("Pattern index μ", fontsize=12)
            plt.title(f"Heatmap of overlaps - N={N_label}, β={beta_label}, r={r_target}", fontsize=14)

            fig5_path = output_dir / f"heatmap_N{N_label}_beta{beta_label}.png"
            plt.savefig(fig5_path, dpi=300, bbox_inches="tight")
            plt.show()
            print(f"Figure 5 saved: {fig5_path}")

            # ============================================================
            # PLOT 3 : mu* (maximum overlap component) for all runs
            # ============================================================

            ofiles = sorted(overlaps_dir.glob(f"overlaps_N{N}_beta*_r*.csv"))

            plt.figure(figsize=(10, 6))

            final_mu = []

            for ofile in ofiles:
                sweeps, ov = load_overlaps(ofile)
                mu_star = np.argmax(np.abs(ov[-1]))
                final_mu.append(mu_star)

                sweeps_plot = fix_sweeps(sweeps)
                plt.plot(sweeps_plot, ov[:, mu_star], alpha=0.4, linewidth=1)

            plt.xlabel("Number of sweeps", fontsize=12)
            plt.ylabel(f"|q_μ*| (maximum overlap component)", fontsize=12)
            plt.title(f"Evolution of μ* for all runs - N={N_label}, β={beta_label}", fontsize=14)
            plt.grid(True, alpha=0.3)

            fig3_path = output_dir / f"mu_star_all_N{N_label}_beta{beta_label}.png"
            plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
            plt.show()
            print(f"Figure 3 saved: {fig3_path}")

            # ============================================================
            # PLOT 6 : Distribution histogram of mu*
            # ============================================================

            plt.figure(figsize=(8, 5))
            plt.hist(final_mu, bins=np.arange(max(final_mu)+2)-0.5, edgecolor='black', alpha=0.7)
            plt.xlabel("Pattern index μ*", fontsize=12)
            plt.ylabel("Frequency", fontsize=12)
            plt.title(f"Distribution of μ* - N={N_label}, β={beta_label}", fontsize=14)
            plt.grid(True, alpha=0.3, axis='y')
            plt.xticks(np.arange(max(final_mu)+1))

            fig6_path = output_dir / f"mu_star_hist_N{N_label}_beta{beta_label}.png"
            plt.savefig(fig6_path, dpi=300, bbox_inches="tight")
            plt.show()
            print(f"Figure 6 saved: {fig6_path}")

    # ============================================================
    # PLOT 7 : Conditional overlap (filtered by |q| ≈ 1)
    # ============================================================

    plt.figure(figsize=(10, 6))

    for i, alpha_dir in enumerate(alpha_dirs, start=1):

        alpha = float(alpha_dir.name.split("_")[1])
        
        # Find the overlaps directory
        overlaps_dir = find_overlaps_dir(alpha_dir, N, beta)

        if overlaps_dir is None:
            continue

        curves = []
        sweeps_ref = None

        for ofile in overlaps_dir.glob(f"overlaps_N{N}_beta*_r*.csv"):

            sweeps, ov = load_overlaps(ofile)
            mu_star = np.argmax(np.abs(ov[-1]))

            # Keep only runs where the final overlap is close to 1
            if np.isclose(np.abs(ov[-1, mu_star]), 1.0, atol=1e-3):
                curves.append(np.abs(ov[:, mu_star]))
                sweeps_ref = fix_sweeps(sweeps)

        if len(curves) == 0:
            print(f"  No conditional curves for alpha={alpha:.3f}")
            continue

        # Truncate to the minimum length for consistent plotting
        min_len = min(len(c) for c in curves)
        curves = np.array([c[:min_len] for c in curves])
        mean_curve = curves.mean(axis=0)
        std_curve = curves.std(axis=0)

        # Plot mean curve with error band
        plt.plot(sweeps_ref[:min_len], mean_curve, label=f"α = {alpha:.3f}", linewidth=2)
        plt.fill_between(sweeps_ref[:min_len], 
                         mean_curve - std_curve, 
                         mean_curve + std_curve, 
                         alpha=0.15)

    plt.xscale("log")
    plt.xlabel("Number of sweeps (log scale)", fontsize=12)
    plt.ylabel("|q_μ*| (conditional, |q| ≈ 1)", fontsize=12)
    plt.title(f"Conditional overlap (|q|≈1) - N={N_label}, β={beta_label}", fontsize=14)
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)

    fig7_path = output_dir / f"conditional_N{N_label}_beta{beta_label}.png"
    plt.savefig(fig7_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Figure 7 saved: {fig7_path}")

    print("\n" + "="*60)
    print("All figures have been successfully generated!")
    print(f"Output directory: {output_dir.resolve()}")
    print("="*60)