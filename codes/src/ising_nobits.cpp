//
//  isingnobits.cpp
//  hopfield
//
//  Created by Bastien on 20/04/2026.
//
#include "ising_nobits.hpp"

#include "main.hpp"
#include "gsl_math.h"
#include "gsl_randist.h"
#include <algorithm>
#include <iostream>

// =====================================================
// ENERGY
// =====================================================

int IsingNoBits::DeltaE(int spin, int realization) {

    int sum = 0;

    for (int j : neighbors[spin])
        sum += spins_set[realization * N + j];

    return spins_set[realization * N + spin] * sum;
}

void IsingNoBits::DeltaE_all(int spin, std::vector<int>& delta_E) {

    delta_E.assign(n_bits, 0);

    // Loop over neighbors once
    for (int k = 0; k < neighbors[spin].size(); ++k) {

        const int j = neighbors[spin][k];

        // replica loop is contiguous in memory
        for (int r = 0; r < n_bits; ++r) {

            delta_E[r] += spins_set[j * n_bits + r];
        }
    }

    // multiply by central spin
    for (int r = 0; r < n_bits; ++r) {
        delta_E[r] *= spins_set[spin * n_bits + r];
    }
}

// =====================================================
// SHARED RNG
// =====================================================

void IsingNoBits::runSweepsSharedRNG(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {

    const int total_sweeps = getNSweeps();  
    const int progress_stride = std::max(1, total_sweeps / 10);
    const int save_stride = save ? std::max(1, (int)std::round(1.0 / freq)) : 0;

    std::vector<int> delta_E(n_bits);

    if (save and burn_in<=0){SaveSpinConfigurations(0);}  

    for (int sweep = 0; sweep < total_sweeps; ++sweep) {

        for (int step = 0; step < N; ++step) {

            const int spin = gsl_rng_uniform_int(ran, N);
            const int rng = randomNumber(ran, degrees[spin]);

            DeltaE_all(spin, delta_E);

            for (int r = 0; r < n_bits; ++r) {

                const int dE = delta_E[r];

                if (dE <= 0 || rng >= dE) {
                    spins_set[spin * n_bits + r]; *= -1;
                }
            }
        }

        saveAndReport(sweep + 1, save, save_stride, total_sweeps, progress_stride);
    }

    std::cout << "\n";
}

// =====================================================
// INDEPENDENT RNG
// =====================================================

void IsingNoBits::runSweepsIndependentRNG(gsl_rng* ran, bool save, double freq, int burn_in, bool talk) {

    const int total_sweeps = getNSweeps();  
    const int progress_stride = std::max(1, total_sweeps / 10);
    const int save_stride = save ? std::max(1, (int)std::round(1.0 / freq)) : 0;

    std::vector<int> delta_E(n_bits);

    if (save and burn_in<=0){SaveSpinConfigurations(0);}    

    for (int sweep = 0; sweep < total_sweeps; ++sweep) {

        for (int step = 0; step < N; ++step) {

            const int spin = gsl_rng_uniform_int(ran, N);

            DeltaE_all(spin, delta_E);

            for (int r = 0; r < n_bits; ++r) {

                const int dE = delta_E[r];

                if (dE <= 0) {
                    spins_set[spin * n_bits + r]; *= -1;
                } else {
                    const int rng = randomNumber(ran, degrees[spin]);
                    if (rng >= dE)
                        spins_set[spin * n_bits + r]; *= -1;
                }
            }
        }

        saveAndReport(sweep + 1, save, save_stride, total_sweeps, progress_stride, burn_in, talk);
    }

    std::cout << "\n";
}