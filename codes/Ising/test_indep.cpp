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
#include <omp.h>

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
        mkdir(current.c_str(), 0755);   // ignore "already exists" error
    }
}

// =============================================================================
// Deterministic seed from (iT, run, stream): independent of the thread,
// so results are reproducible whatever the number of threads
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

// Format seconds as "1h02m03s" / "2m03s" / "12s"
static string fmt_time(double s) {
    long t = (long)round(s);
    ostringstream o;
    if (t >= 3600)      o << t / 3600 << "h" << setw(2) << setfill('0') << (t % 3600) / 60
                          << "m" << setw(2) << t % 60 << "s";
    else if (t >= 60)   o << t / 60 << "m" << setw(2) << setfill('0') << t % 60 << "s";
    else                o << t << "s";
    return o.str();
}

// =============================================================================
// Main
// =============================================================================

int main() {

    // ── Realization parameters ────────────────────
    const int  R          = 50;      // number of independent runs per temperature
    const bool RUN_NOBITS = true;    // false: bitwise only
    const unsigned long seed_offset = 0;   // change to get a completely new set of runs

    // ── Temperature range (same as base code) ─────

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

    cout << "Temperatures: ";
    for (double T : temperatures)
        cout << T << "  ";
    cout << "\n";


    // ── Lattice sizes ─────────────────────────────

    vector<int> N_vals = {128*128};

    for (int N_spins : N_vals) {

        auto start = chrono::steady_clock::now();

        cout << "\n##############################################\n";
        cout << "N = " << N_spins << "  R = " << R
             << "  threads = " << omp_get_max_threads()
             << "  nobits = " << (RUN_NOBITS ? "on" : "off") << "\n";
        cout << "##############################################\n";


        // ── Build the job list (T, run) ───────────
        // Adaptive N_sweeps computed exactly as in the base code

        struct Job { int iT; double T; int k; int exp_sweeps; int N_sweeps; };
        vector<Job> jobs;

        for (int i = 0; i < (int)temperatures.size(); ++i) {

            const int iT = (int)temperatures.size() - i - 1;
            const double T = temperatures[iT];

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

            const int N_sweeps = 1 << (exp_sweeps + 1);

            for (int k = 0; k < R; ++k)
                jobs.push_back({iT, T, k, exp_sweeps, N_sweeps});
        }

        // Longest jobs first: better load balancing with schedule(dynamic)
        stable_sort(jobs.begin(), jobs.end(),
                    [](const Job& a, const Job& b) { return a.N_sweeps > b.N_sweeps; });

        const int nb_jobs = (int)jobs.size();

        // Total work in sweeps, used for a progress/ETA estimate that
        // accounts for jobs having different lengths
        double total_work = 0;
        for (const Job& j : jobs) total_work += j.N_sweeps;
        double done_work = 0;
        int n_done = 0;

        cout << "Total jobs: " << nb_jobs << "\n" << endl;


        // ── Parallel loop over (T, run) ───────────

        #pragma omp parallel for schedule(dynamic)
        for (int job_id = 0; job_id < nb_jobs; ++job_id) {

            const Job& job = jobs[job_id];
            const double T = job.T;
            const double betaJ = 1.0 / T;

            const double t_job_start = omp_get_wtime();

            #pragma omp critical(print_info)
            {
                cout << "[start] T=" << fixed << setprecision(4) << T
                     << "  run " << job.k + 1 << "/" << R
                     << "  N_sweeps=2^" << job.exp_sweeps + 1
                     << "  thread=" << omp_get_thread_num() << endl;
            }

            // Per-job RNGs
            gsl_rng* ran_init   = gsl_rng_alloc(gsl_rng_gfsr4);
            gsl_rng* ran_bits   = gsl_rng_alloc(gsl_rng_gfsr4);
            gsl_rng* ran_nobits = gsl_rng_alloc(gsl_rng_gfsr4);

            gsl_rng_set(ran_init,   mix_seed(job.iT, job.k + seed_offset, 1));
            gsl_rng_set(ran_bits,   mix_seed(job.iT, job.k + seed_offset, 2));
            gsl_rng_set(ran_nobits, mix_seed(job.iT, job.k + seed_offset, 3));

            // Per-job models
            IsingBits   bits(N_spins, 1, job.N_sweeps);
            IsingNoBits nobits(N_spins, 1, job.N_sweeps);

            bits.initNetwork_2D_PBC();
            nobits.initNetwork_2D_PBC();

            bits.setBeta(betaJ);
            nobits.setBeta(betaJ);
            bits.setNSweeps(job.N_sweeps);
            nobits.setNSweeps(job.N_sweeps);

            // Fresh initial conditions for this (T, run)
            bits.initSpinsBits(ran_init);
            bits.toCanonical();
            auto config_init = bits.getSpinsConfig();

            if (RUN_NOBITS)
                nobits.initSpinsFromConfig(config_init);

            // Output folders: Ising/{bits,nobits}/N/T/run_k (distinct per job)
            const string root = "../../results/Ising";

            ostringstream tag;
            tag << "N" << N_spins
                << "/T_" << fixed << setprecision(5) << T
                << "/run_" << setw(3) << setfill('0') << job.k;

            const string folder_bits   = root + "/bits/"   + tag.str();
            const string folder_nobits = root + "/nobits/" + tag.str();

            // Bits
            make_dir(folder_bits);
            bits.SetBaseFolder(folder_bits.c_str());

            bits.OpenSpinFiles();
            bits.runSweeps(ran_bits, /*save=*/true, 0.005,
                           /*burn_in=*/job.N_sweeps/2, /*talk=*/false);
            bits.SaveSpinConfigurations(job.N_sweeps);
            bits.CloseSpinFiles();

            // NoBits
            if (RUN_NOBITS) {
                make_dir(folder_nobits);
                nobits.SetBaseFolder(folder_nobits.c_str());

                nobits.OpenSpinFiles();
                nobits.runSweepsIndependentRNG(ran_nobits, /*save=*/true, 0.005,
                                               /*burn_in=*/job.N_sweeps/2, /*talk=*/false);
                nobits.SaveSpinConfigurations(job.N_sweeps);
                nobits.CloseSpinFiles();
            }

            gsl_rng_free(ran_init);
            gsl_rng_free(ran_bits);
            gsl_rng_free(ran_nobits);

            const double t_job = omp_get_wtime() - t_job_start;

            #pragma omp critical(print_info)
            {
                ++n_done;
                done_work += job.N_sweeps;

                const double elapsed =
                    chrono::duration<double>(chrono::steady_clock::now() - start).count();
                const double frac = done_work / total_work;
                const double eta  = elapsed * (1.0 - frac) / frac;

                cout << "[done " << n_done << "/" << nb_jobs << "]"
                     << "  T=" << fixed << setprecision(4) << T
                     << "  run " << job.k + 1 << "/" << R
                     << "  job=" << fmt_time(t_job)
                     << "  progress=" << setprecision(1) << 100.0 * frac << "%"
                     << "  elapsed=" << fmt_time(elapsed)
                     << "  ETA~" << fmt_time(eta)
                     << endl;
            }
        }


        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double>(end - start).count();

        cout << "\nN = " << N_spins
             << " done, " << fmt_time(elapsed) << " (" << elapsed << " s)\n";
    }

    return 0;
}