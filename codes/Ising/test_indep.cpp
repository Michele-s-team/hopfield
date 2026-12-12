#include <iostream>
#include <iomanip>
#include <cstdio>
#include <cstdlib>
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
        mkdir(current.c_str(), 0755);   // ignore "already exists" error
    }
}

// =============================================================================
// Deterministic seed from (iT, run, stream)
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
// One job = one (T, run): same body as the loop of the sequential code
// =============================================================================

struct Job { int iT; double T; int k; int exp_sweeps; int N_sweeps; };

void run_job(const Job& job, int N_spins, int R, bool RUN_NOBITS,
             unsigned long seed_offset, bool talk) {

    const double betaJ = 1.0 / job.T;

    // ── Random number generators ──────────────────
    gsl_rng* ran_init   = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_bits   = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_nobits = gsl_rng_alloc(gsl_rng_gfsr4);

    gsl_rng_set(ran_init,   mix_seed(job.iT, job.k + seed_offset, 1));
    gsl_rng_set(ran_bits,   mix_seed(job.iT, job.k + seed_offset, 2));
    gsl_rng_set(ran_nobits, mix_seed(job.iT, job.k + seed_offset, 3));

    // ── Initialize models (N_sweeps=1 at construction, as in the base code) ──
    IsingBits   bits(N_spins, 1, 1);
    IsingNoBits nobits(N_spins, 1, 1);

    bits.initNetwork_2D_PBC();
    nobits.initNetwork_2D_PBC();

    // ── Initialize identical spin configurations ──
    bits.initSpinsBits(ran_init);

    if (RUN_NOBITS) {
        bits.toCanonical();
        auto config_init = bits.getSpinsConfig();
        nobits.initSpinsFromConfig(config_init);
    }

    // ── Same call order as the base code ──────────
    bits.setBeta(betaJ);
    nobits.setBeta(betaJ);

    // Output directories : Ising/{bits,nobits}/N/T/run_k
    const string root = "../../results/Ising";

    ostringstream tag;
    tag << "N" << N_spins
        << "/T_" << fixed << setprecision(5) << job.T
        << "/run_" << setw(3) << setfill('0') << job.k;

    const string folder_bits   = root + "/bits/"   + tag.str();
    const string folder_nobits = root + "/nobits/" + tag.str();

    make_dir(folder_bits);
    if (RUN_NOBITS) make_dir(folder_nobits);

    bits.SetBaseFolder(folder_bits.c_str());
    nobits.SetBaseFolder(folder_nobits.c_str());

    bits.setBeta(betaJ);
    nobits.setBeta(betaJ);

    bits.setNSweeps(job.N_sweeps);
    nobits.setNSweeps(job.N_sweeps);

    // Bits
    bits.OpenSpinFiles();
    bits.runSweeps(ran_bits, /*save=*/true, 0.005, /*burn_in=*/job.N_sweeps/2, talk);
    bits.SaveSpinConfigurations(job.N_sweeps);
    bits.CloseSpinFiles();

    // NoBits
    if (RUN_NOBITS) {
        nobits.OpenSpinFiles();
        nobits.runSweepsIndependentRNG(ran_nobits, /*save=*/true, 0.005,
                                       /*burn_in=*/job.N_sweeps/2, talk);
        nobits.SaveSpinConfigurations(job.N_sweeps);
        nobits.CloseSpinFiles();
    }

    gsl_rng_free(ran_init);
    gsl_rng_free(ran_bits);
    gsl_rng_free(ran_nobits);
}

// =============================================================================
// Main
//   ./ising_runs          -> run all jobs sequentially
//   ./ising_runs count    -> print the number of jobs and exit
//   ./ising_runs <job_id> -> run only this job (one process per job)
// =============================================================================

int main(int argc, char** argv) {

    // ── Realization parameters ────────────────────
    const int  R          = 50;      // number of independent runs per temperature
    const bool RUN_NOBITS = true;    // false: bitwise only
    const bool TALK       = false;   // verbosity of runSweeps
    const unsigned long seed_offset = 0;   // change to get a completely new set of runs

    const int N_spins = 10*10;       // 128*128 for production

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

    // ── Build the job list (T, run) ───────────────
    // Adaptive N_sweeps computed exactly as in the base code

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

    // Longest jobs first (deterministic, identical in every process)
    stable_sort(jobs.begin(), jobs.end(),
                [](const Job& a, const Job& b) { return a.N_sweeps > b.N_sweeps; });

    const int nb_jobs = (int)jobs.size();

    // ── Command line ──────────────────────────────
    if (argc > 1 && string(argv[1]) == "count") {
        cout << nb_jobs << endl;
        return 0;
    }

    int first = 0, last = nb_jobs;
    if (argc > 1) {
        first = atoi(argv[1]);
        if (first < 0 || first >= nb_jobs) {
            cerr << "job_id out of range (0.." << nb_jobs - 1 << ")" << endl;
            return 1;
        }
        last = first + 1;
    }

    // ── Run the selected job(s) ───────────────────
    for (int job_id = first; job_id < last; ++job_id) {

        const Job& job = jobs[job_id];
        auto t0 = chrono::steady_clock::now();

        cout << "[start " << job_id + 1 << "/" << nb_jobs << "]"
             << "  N=" << N_spins
             << "  T=" << fixed << setprecision(4) << job.T
             << "  run " << job.k + 1 << "/" << R
             << "  N_sweeps=2^" << job.exp_sweeps + 1 << endl;

        run_job(job, N_spins, R, RUN_NOBITS, seed_offset, TALK);

        double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

        cout << "[done  " << job_id + 1 << "/" << nb_jobs << "]"
             << "  T=" << fixed << setprecision(4) << job.T
             << "  run " << job.k + 1 << "/" << R
             << "  job=" << fmt_time(dt) << endl;
    }

    return 0;
}