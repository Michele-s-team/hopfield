#include <iostream>
#include <iomanip>
#include <cstdio>
#include <cmath>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <sys/stat.h>

using namespace std;

#include "gsl_rng.h"
#include "gsl_math.h"
#include "gsl_sf_log.h"
#include "gsl_randist.h"

#include "main.hpp"
#include "int.hpp"
#include "simulation_base.hpp"
#include "ising_model.hpp"
#include "ising_nobits.hpp"
#include "ising_bits.hpp"


// =============================================================================
// Create a directory
// =============================================================================

void make_dir(const string& path) {
    string current;
    stringstream ss(path);
    string part;
    if (!path.empty() && path[0] == '/') current = "/";
    while (getline(ss, part, '/')) {
        if (part.empty()) continue;
        current += part + "/";
        mkdir(current.c_str(), 0755);   // ignore l'erreur "existe déjà"
    }
}

// =============================================================================
// Graine déterministe par (iT, run, flux) : runs indépendants et reproductibles
// =============================================================================

static unsigned long mix_seed(unsigned long a, unsigned long b, unsigned long c) {
    unsigned long x = a * 0x9E3779B97F4A7C15UL
                    + b * 0xBF58476D1CE4E5B9UL
                    + c * 0x94D049BB133111EBUL + 1UL;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9UL;
    x ^= x >> 27; x *= 0x94D049BB133111EBUL;
    x ^= x >> 31;
    return x;
}

// =============================================================================
// Main
// =============================================================================

int main() {

    // ── Paramètres des réalisations ───────────────
    const int  R          = 50;      // nombre de runs par température
    const bool RUN_NOBITS = true;    // false pour ne faire tourner que bitwise
    const unsigned long seed_offset = 0;  // change-le pour refaire un jeu de runs complètement nouveau

    int N_sweeps = 1;


    // ── Temperature range (identique au code de base) ──

    vector<double> temperatures;

    const double Tc = 2.0 / log(1.0 + sqrt(2.0));
    const double T_min = 1;
    const double T_max = 3;
    const int n_T = 37;

    const double alpha = 2;

    for (int i = 0; i < n_T; ++i) {

        double u = (double)i / (n_T - 1);
        double s = 2*u - 1;

        double T;

        if (s >= 0)
            T = Tc + (T_max - Tc) * pow(s, alpha);
        else
            T = Tc + (T_min - Tc) * pow(-s, alpha);

        temperatures.push_back(T);
    }

    for (double T : temperatures)
        cout << T << "  ";

    cout << "\n";


    // ── Random number generators ──────────────────

    gsl_rng* ran_init   = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_bits   = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_nobits = gsl_rng_alloc(gsl_rng_gfsr4);


    // ── Lattice sizes ─────────────────────────────

    vector<int> N_vals = {5*5};

    for (int N_spins : N_vals) {

        auto start = chrono::steady_clock::now();

        cout << "\n##############################################\n";
        cout << "N = " << N_spins << "  R = " << R << "\n";
        cout << "##############################################\n";


        // ── Initialize models ─────────────────────

        IsingBits bits(N_spins, 1, N_sweeps);
        IsingNoBits nobits(N_spins, 1, N_sweeps);

        bits.initNetwork_2D_PBC();
        nobits.initNetwork_2D_PBC();

        cout << "Networks initialized\n";


        // ── Temperature sweep ─────────────────────

        for (int i = 0; i < (int)temperatures.size(); ++i) {

            const int iT = (int)temperatures.size() - i - 1;
            double T = temperatures[iT];
            double betaJ = 1.0 / T;

            bits.setBeta(betaJ);
            nobits.setBeta(betaJ);


            // ── Adaptive N_sweeps (identique au code de base) ──

            double dT;

            if (i == 0) {
                dT = abs(temperatures[temperatures.size()-1]
                       - temperatures[temperatures.size()-2]);
            }
            else if (i == (int)temperatures.size()-1) {
                dT = abs(temperatures[1] - temperatures[0]);
            }
            else {
                dT = abs(temperatures[temperatures.size()-i]
                       - temperatures[temperatures.size()-i-2]) / 2.0;
            }

            const double dT_ref = (T_max - T_min) / (n_T - 1);

            const int exp_base = 15;
            const int exp_max = 19;

            int exp_sweeps =
                exp_base + (int)round(log2(dT_ref / dT));

            exp_sweeps = max(exp_base, min(exp_max, exp_sweeps));

            N_sweeps = 1 << (exp_sweeps + 1);

            bits.setNSweeps(N_sweeps);
            nobits.setNSweeps(N_sweeps);


            cout << "N=" << N_spins
                 << "  T=" << fixed << setprecision(4) << T
                 << "  dT=" << setprecision(4) << dT
                 << "  N_sweeps=2^" << exp_sweeps
                 << "  Step " << i+1 << "/" << temperatures.size()
                 << endl;


            // ── R runs indépendants à ce T ────────

            for (int k = 0; k < R; ++k) {

                // Nouvelles graines pour ce (T, run)
                gsl_rng_set(ran_init,   mix_seed(iT, k + seed_offset, 1));
                gsl_rng_set(ran_bits,   mix_seed(iT, k + seed_offset, 2));
                gsl_rng_set(ran_nobits, mix_seed(iT, k + seed_offset, 3));

                // Nouvelles conditions initiales
                bits.initSpinsBits(ran_init);
                bits.toCanonical();
                auto config_init = bits.getSpinsConfig();

                if (RUN_NOBITS)
                    nobits.initSpinsFromConfig(config_init);

                // Dossiers : Ising/{bits,nobits}/N/T/run_k
                const string root = "../../results/Ising";

                ostringstream tag;
                tag << "N" << N_spins
                    << "/T_" << fixed << setprecision(5) << T
                    << "/run_" << setw(3) << setfill('0') << k;

                const string folder_bits   = root + "/bits/"   + tag.str();
                const string folder_nobits = root + "/nobits/" + tag.str();

                make_dir(folder_bits);
                bits.SetBaseFolder(folder_bits.c_str());

                // Bits
                bits.OpenSpinFiles();
                bits.runSweeps(ran_bits, /*save=*/true, 0.005,
                               /*burn_in=*/N_sweeps/2, /*talk=*/false);
                bits.SaveSpinConfigurations(N_sweeps);
                bits.CloseSpinFiles();

                // NoBits
                if (RUN_NOBITS) {
                    make_dir(folder_nobits);
                    nobits.SetBaseFolder(folder_nobits.c_str());

                    nobits.OpenSpinFiles();
                    nobits.runSweepsIndependentRNG(ran_nobits, /*save=*/true, 0.005,
                                                   /*burn_in=*/N_sweeps/2, /*talk=*/false);
                    nobits.SaveSpinConfigurations(N_sweeps);
                    nobits.CloseSpinFiles();
                }

                cout << "  T=" << fixed << setprecision(4) << T
                     << "  run " << k+1 << "/" << R << " done" << endl;
            }
        }


        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double>(end - start).count();

        cout << "\nN = " << N_spins
             << " done, " << elapsed << " s\n";
    }


    // ── Free RNGs ─────────────────────────────────

    gsl_rng_free(ran_init);
    gsl_rng_free(ran_bits);
    gsl_rng_free(ran_nobits);

    return 0;
}