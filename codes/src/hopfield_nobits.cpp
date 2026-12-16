//
//  hopfield_nobits.cpp
//  hopfield
//
//  Created by Bastien on 12/05/2026.
//  Condensed on 23/07/2026: the three ΔE formulations (neighbors / overlaps /
//  overlaps-non-neighbors) and the shared-RNG / independent-RNG sweep loops
//  are each merged into a single parameterized implementation, selected by
//  SweepMode. The public entry points choose between the overlaps and neighbors
//  formulations; the _overlaps variants then choose between pure overlaps and
//  overlaps + non-neighbor couplings.
//

#include "hopfield_nobits.hpp"

#include "main.hpp"
#include "gsl_math.h"
#include "gsl_randist.h"
#include <numeric>
#include <algorithm>
#include <chrono>


// =====================================================
// ENERGY COMPUTATION (all replicas at once, dispatched by mode)
// =====================================================
//   NEIGHBORS              : ΔE from direct neighbor couplings   (sparse graphs)
//   OVERLAPS               : ΔE from pure pattern overlaps       (dense/fully-connected graphs)
//   OVERLAPS_NON_NEIGHBORS : overlaps corrected by non-neighbor couplings (dense, non-complete graphs)
void HopfieldNoBits::DeltaE_all(int spin, SweepMode mode, vector<int>& delta_E) {
    delta_E.assign(n_bits, 0);

    switch (mode) {
        case SweepMode::NEIGHBORS:
            for (int k = 0; k < neighbors[spin].size(); ++k) {
                int j = neighbors[spin][k];
                for (int r = 0; r < n_bits; ++r)
                    delta_E[r] += couplings[spin][k * n_bits + r] * spins_set[j * n_bits + r];
            }
            for (int r = 0; r < n_bits; ++r)
                delta_E[r] *= spins_set[spin * n_bits + r];
            break;

        case SweepMode::OVERLAPS:
            for (int mu = 0; mu < P; ++mu)
                for (int r = 0; r < n_bits; ++r)
                    delta_E[r] += patterns[spin * P * n_bits + mu * n_bits + r] * overlaps[mu * n_bits + r];
            for (int r = 0; r < n_bits; ++r) {
                delta_E[r] *= spins_set[spin * n_bits + r];
                delta_E[r] -= P;
            }
            break;

        case SweepMode::OVERLAPS_NON_NEIGHBORS:
            for (int r = 0; r < n_bits; ++r) {
                for (int mu = 0; mu < P; ++mu)
                    delta_E[r] += patterns[spin * P * n_bits + mu * n_bits + r] * overlaps[mu * n_bits + r];
                for (int i = 0; i < non_neighbors[spin].size(); ++i) {
                    int j = non_neighbors[spin][i];
                    delta_E[r] -= couplings_nonneighbors[spin][i * n_bits + r] * spins_set[j * n_bits + r];
                }
                delta_E[r] *= spins_set[spin * n_bits + r];
                delta_E[r] -= P;
            }
            break;
    }
}

// Flips spin `spin` for replica `r`, updating the pattern overlaps first
// whenever the mode depends on them (every mode except NEIGHBORS).
void HopfieldNoBits::FlipSpin(int spin, int r, SweepMode mode) {
    if (mode != SweepMode::NEIGHBORS) {
        for (int mu = 0; mu < P; ++mu) {
            overlaps[mu * n_bits + r] -=
                2 * patterns[spin * P * n_bits + mu * n_bits + r] * spins_set[spin * n_bits + r];
        }
    }
    spins_set[spin * n_bits + r] *= -1;
}


void HopfieldNoBits::compute_escapes(vector<int>& max_escape_threshold, bool talk){

    auto beta = getBeta();

    double mean_degree  = std::accumulate(degrees.begin(), degrees.end(), 0.0) / degrees.size();
    double rho = mean_degree / (N-1); 
    double desired_escape_ratio=0.05;

    bool condition = beta*rho*sqrt(P)<= log(1.0 / desired_escape_ratio)* sqrt(M_PI/2)/2;

    if (condition){
        if (talk) cout <<"compute tight escape conditions"<<endl;
        auto t1 = std::chrono::steady_clock::now();
        initCouplings();             // computed twice if the method is neighbors-based, not a huge issue as 
                                         // "condition" is only fulfilled at low density
        
        auto t2 = std::chrono::steady_clock::now();
        for (int spin = 0; spin < N; ++spin) {
            vector<int> acc(n_bits, 0);
            for (int k = 0; k < degrees[spin]; ++k)
                for (int r = 0; r < n_bits; ++r) {
                    acc[r] += abs(couplings[spin][k * n_bits + r]);                  
                }
            max_escape_threshold[spin] = *max_element(acc.begin(), acc.end());
        }

        auto t3 = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b-a).count(); };
       

        int mean_escape_threshold = static_cast<int>(accumulate(max_escape_threshold.begin(),
                                                    max_escape_threshold.end(), 0LL)
                                                    / static_cast<double>(max_escape_threshold.size()));

        if (talk) cout << "mean escape condition across all spins: " << mean_escape_threshold << endl;
    }
    else{
        if (talk) cout << "loose escape threshold (P*degree), init skipped" << endl;
        for (int i=0; i<N; i++){max_escape_threshold[i]=P*degrees[i];}

    }
  }

// =====================================================
// CORE SWEEP LOOPS (mode-agnostic)
// =====================================================

void HopfieldNoBits::runSweepsSharedRNG_core(gsl_rng* ran, bool save, double freq, SweepMode mode, int burn_in, bool talk) {
    const int total_sweeps = getNSweeps();
    const int progress_stride = std::max(1, total_sweeps / 10);
    const int save_stride = save ? std::max(1, (int)std::round(1.0 / freq)) : 0;

    std::vector<int> delta_E(n_bits);

    vector<int> max_escape_threshold(N);
    compute_escapes(max_escape_threshold);

    if (save and burn_in<=0){SaveSpinConfigurations(0);}

    for (int sweep = 0; sweep < total_sweeps; ++sweep) {
        for (int step = 0; step < N; ++step) {
            const int spin = gsl_rng_uniform_int(ran, N);
            const int deg_spin = degrees[spin];
            const int rng = randomNumber(ran, max_escape_threshold[spin], N);

            if (rng >= max_escape_threshold[spin]) {
                // Same threshold shared by every replica: unconditional flip
                for (int r = 0; r < n_bits; ++r)
                    FlipSpin(spin, r, mode);
            } else {
                DeltaE_all(spin, mode, delta_E);
                for (int r = 0; r < n_bits; ++r) {
                    if (delta_E[r] <= 0 || rng >= delta_E[r])
                        FlipSpin(spin, r, mode);
                }
            }
        }

        saveAndReport(sweep + 1, save, save_stride, total_sweeps, progress_stride, burn_in, talk);
    }
    if (talk) std::cout << endl;
}

void HopfieldNoBits::runSweepsIndependentRNG_core(gsl_rng* ran, bool save, double freq, SweepMode mode, int burn_in, bool talk) {
    const int total_sweeps = getNSweeps();
    const int progress_stride = std::max(1, total_sweeps / 10);
    const int save_stride = save ? std::max(1, (int)std::round(1.0 / freq)) : 0;

    std::vector<int> delta_E(n_bits);

    if (save and burn_in<=0){SaveSpinConfigurations(0);}

    for (int sweep = 0; sweep < total_sweeps; ++sweep) {
        for (int step = 0; step < N; ++step) {
            const int spin = gsl_rng_uniform_int(ran, N);
            const int deg_spin = degrees[spin];

            DeltaE_all(spin, mode, delta_E);
            for (int r = 0; r < n_bits; ++r) {
                const int rng = randomNumber(ran, P * deg_spin, N);
                const bool flip = (rng >= P * deg_spin) || (delta_E[r] <= 0 || rng >= delta_E[r]);
                if (flip)
                    FlipSpin(spin, r, mode);
            }
        }

        saveAndReport(sweep + 1, save, save_stride, total_sweeps, progress_stride, burn_in, talk);
    }
    if (talk) std::cout << endl;
}

// =====================================================
// SHARED RNG: formulation-specific entry points
// =====================================================

void HopfieldNoBits::runSweepsSharedRNG_overlaps(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    compute_overlaps();

    const int min_deg = *std::min_element(degrees.begin(), degrees.end());
    if (min_deg == N - 1) {
        // Complete graph: pure overlaps, no non-neighbor correction
        if (talk) cout << "Shared RNG: Pure overlaps spin update algorithm" << endl;
        runSweepsSharedRNG_core(ran, save, freq, SweepMode::OVERLAPS, burn_in, talk);
        return;
    }

    // Non-complete dense graph: overlaps + non-neighbor couplings
    initCouplings_nonNeighbors();
    if (talk) cout << "Shared RNG: Overlaps and non-neighbors couplings spin update algorithm" << endl;
    runSweepsSharedRNG_core(ran, save, freq, SweepMode::OVERLAPS_NON_NEIGHBORS,burn_in, talk);
}

void HopfieldNoBits::runSweepsSharedRNG_neighbors(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    initCouplings();
    if (talk) cout << "Shared RNG: Neighbors couplings spin update algorithm" << endl;
    runSweepsSharedRNG_core(ran, save, freq, SweepMode::NEIGHBORS, burn_in, talk);
}

// =====================================================
// INDEPENDENT RNG: formulation-specific entry points
// =====================================================

void HopfieldNoBits::runSweepsIndependentRNG_overlaps(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    compute_overlaps();

    const int min_deg = *std::min_element(degrees.begin(), degrees.end());
    if (min_deg == N - 1) {
        // Complete graph: pure overlaps, no non-neighbor correction
        if (talk) cout << "Independent RNG: Pure overlaps spin update algorithm" << endl;
        runSweepsIndependentRNG_core(ran, save, freq, SweepMode::OVERLAPS, burn_in, talk);
        return;
    }

    // Non-complete dense graph: overlaps + non-neighbor couplings
    initCouplings_nonNeighbors();
    if (talk) cout << "Independent RNG: Overlaps and non-neighbors couplings spin update algorithm" << endl;
    runSweepsIndependentRNG_core(ran, save, freq, SweepMode::OVERLAPS_NON_NEIGHBORS, burn_in, talk);
}

void HopfieldNoBits::runSweepsIndependentRNG_neighbors(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    initCouplings();
    if (talk) cout << "Independent RNG: Neighbors couplings spin update algorithm" << endl;
    runSweepsIndependentRNG_core(ran, save, freq, SweepMode::NEIGHBORS, burn_in, talk);
}

// =====================================================
// PUBLIC ENTRY POINTS (automatic choice of formulation)
// =====================================================

void HopfieldNoBits::runSweepsSharedRNG(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    const double alpha = (double)P / N;
    const double mean_degree = std::accumulate(degrees.begin(), degrees.end(), 0.0) / degrees.size();
    const double rho = mean_degree / (N - 1);

    double beta=getBeta();

    const double c_n  = 1.0;
    const double c_a  = 0.70;
    const double c_nn = 0.545;
    const double c_f  = 0.66;
    const double c_es = c_f;   // fit hypothesis

     // Probabilities
    const double Pesc = std::exp(-2.0 * beta * alpha * rho * (N - 1));
    const double t = beta * std::sqrt(alpha * rho);
    const double Pflip = 1.0 / std::sqrt(1.0 + 1.6 * t + 3.27 * t * t);

    const double T_neigh = (1.0 - Pesc) * rho * c_n;

    const double T_over =
        (1.0 - Pesc) * ((1.0 - rho) * c_nn + alpha * (c_a + Pflip * c_f))
        + Pesc * alpha * c_es;

    if (T_neigh >= T_over) {
        // Dense graph: overlap formulation is cheaper
        runSweepsSharedRNG_overlaps(ran, save, freq, burn_in, talk);
    } else {
        // Sparse graph: direct neighbor-coupling formulation is cheaper
        runSweepsSharedRNG_neighbors(ran, save, freq, burn_in, talk);
    }
}

void HopfieldNoBits::runSweepsIndependentRNG(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {
    const double alpha = (double)P / N;
    const double mean_degree = std::accumulate(degrees.begin(), degrees.end(), 0.0) / degrees.size();
    const double rho = mean_degree / (N - 1);

    double beta=getBeta();

    // Unit costs

    const double c_n  = 1.0;
    const double c_a  = 1.16;
    const double c_nn = 0.58; 
    const double c_f  = 1.05; // fit hypothesis

    // Flip probability
    const double t = beta * std::sqrt(alpha * rho);
    const double Pflip = 1.0 / std::sqrt(1.0 + 1.6 * t + 3.27 * t * t);

    // Estimated computational costs
    const double T_neigh = rho * c_n;
    const double T_over = alpha * (c_a + Pflip * c_f) + (1.0 - rho) * c_nn;

    if (T_neigh >= T_over) {
        // Dense graph: overlap formulation is cheaper
        runSweepsIndependentRNG_overlaps(ran, save, freq, burn_in, talk);
    } else {
        // Sparse graph: direct neighbor-coupling formulation is cheaper
        runSweepsIndependentRNG_neighbors(ran, save, freq, burn_in, talk);
    }
}