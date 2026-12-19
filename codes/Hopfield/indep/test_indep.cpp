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
#include "hopfield_model.hpp"
#include "hopfield_nobits.hpp"
#include "hopfield_bits.hpp"

BitSet BitSet_one;   // required by BitSet::operator-=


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
// Deterministic seed from (i_alpha, run, stream)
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
// One job = one (beta, alpha, run)
// =============================================================================

struct Job { int i_beta; double beta; int i_alpha; int P; double alpha; int k; int exp_sweeps; int N_sweeps; };

void run_job(const Job& job, int N_spins, double corruption,
             bool RUN_NOBITS, unsigned long seed_offset, bool talk) {

    const double beta = job.beta;

    // ── Random number generators ──────────────────
    gsl_rng* ran_init     = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_patterns = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_bits     = gsl_rng_alloc(gsl_rng_gfsr4);
    gsl_rng* ran_nobits   = gsl_rng_alloc(gsl_rng_gfsr4);

    // Patterns and initial state do not depend on beta: same disorder at all beta
    gsl_rng_set(ran_init,     mix_seed(job.i_alpha, job.k + seed_offset, 1));
    gsl_rng_set(ran_bits,     mix_seed(job.i_alpha, job.k + seed_offset, 2 + 10*job.i_beta));
    gsl_rng_set(ran_nobits,   mix_seed(job.i_alpha, job.k + seed_offset, 3 + 10*job.i_beta));
    gsl_rng_set(ran_patterns, mix_seed(job.i_alpha, job.k + seed_offset, 4));

    // ── Initialize models ─────────────────────────
    HopfieldBits   bits(N_spins, beta, job.N_sweeps, job.P);
    HopfieldNoBits nobits(N_spins, beta, job.N_sweeps, job.P);

    bits.initNetwork_FullyConnected();
    nobits.initNetwork_FullyConnected();

    // ── Same patterns and same initial state for both ──
    // Start from a slightly corrupted pattern, to probe retrieval
    bits.initPatternsBits(ran_patterns);
    auto patterns_bits = bits.getPatternsBits();
    const int mu = gsl_rng_uniform_int(ran_init, job.P);
    auto corrupted = bits.corruptPattern(patterns_bits, mu, corruption, ran_init);
    bits.initSpinsFromConfigBits(corrupted);

    vector<int> patterns = bits.getPatternsBitsToCanonical();

    if (RUN_NOBITS) {
        bits.toCanonical();
        auto config_init = bits.getSpinsConfig();
        nobits.initPatternsFromConfig(patterns);
        nobits.initSpinsFromConfig(config_init);
    }

    // ── Same call order as the base code ──────────
    bits.setBeta(beta);
    nobits.setBeta(beta);

    // Output directories : Hopfield/indep/{bits,nobits}/beta/N/alpha/run_k
    const string root = "../../../results/Hopfield/indep";

    ostringstream tag;
    tag << "beta" << SimulationBase::format_beta(beta)
        << "/N" << N_spins
        << "/alpha_" << fixed << setprecision(4) << job.alpha
        << "/run_" << setw(3) << setfill('0') << job.k;

    const string folder_bits   = root + "/bits/"   + tag.str();
    const string folder_nobits = root + "/nobits/" + tag.str();

    make_dir(folder_bits);
    if (RUN_NOBITS) make_dir(folder_nobits);

    bits.SetBaseFolder(folder_bits.c_str());
    nobits.SetBaseFolder(folder_nobits.c_str());

    bits.setBeta(beta);
    nobits.setBeta(beta);

    bits.setNSweeps(job.N_sweeps);
    nobits.setNSweeps(job.N_sweeps);

    // Bits
    bits.SavePatterns(patterns, job.P);   // needed to compute the overlaps
    bits.OpenSpinFiles();
    bits.runSweeps_overlaps(ran_bits, /*save=*/true, 0.005, /*burn_in=*/job.N_sweeps/2, talk);
    bits.SaveSpinConfigurations(job.N_sweeps);
    bits.CloseSpinFiles();

    // NoBits
    if (RUN_NOBITS) {
        nobits.SavePatterns(patterns, job.P);
        nobits.OpenSpinFiles();
        nobits.runSweepsIndependentRNG_overlaps(ran_nobits, /*save=*/true, 0.005,
                                       /*burn_in=*/job.N_sweeps/2, talk);
        nobits.SaveSpinConfigurations(job.N_sweeps);
        nobits.CloseSpinFiles();
    }

    gsl_rng_free(ran_init);
    gsl_rng_free(ran_patterns);
    gsl_rng_free(ran_bits);
    gsl_rng_free(ran_nobits);
}

// =============================================================================
// Main
//   ./indep <k>   -> run number k (0..R-1): all betas and alphas, one after the other
//   Used with a Slurm job array: k = SLURM_ARRAY_TASK_ID
// =============================================================================

int main(int argc, char** argv) {

    // ── Realization parameters ────────────────────
    const vector<double> betas = {1}; //20.0, 4.0, 2.0};   // inverse temperatures
    const int    R        = 50;      // number of independent runs (= size of the job array)
    const bool RUN_NOBITS = true;    // false: bitwise only
    const bool TALK       = false;   // verbosity of runSweeps
    const unsigned long seed_offset = 0;   // change to get a completely new set of runs

    const int    N_spins    = 32 * 32;
    const double corruption = 0.05;    // fraction of flipped spins in the initial state

    if (argc < 2) {
        cerr << "usage: " << argv[0] << " <run k, 0.." << R - 1 << ">" << endl;
        return 1;
    }
    const int k = atoi(argv[1]);
    if (k < 0 || k >= R) {
        cerr << "run index out of range (0.." << R - 1 << ")" << endl;
        return 1;
    }

    // ── Alpha grid, refined around alpha_c (AGS, T = 0) ──
    const double alpha_c   = 0.138;
    const double alpha_min = 0.01;
    const double alpha_max = 0.28;
    const int    n_alpha   = 27;
    const double alpha_pow = 1.5;      // larger = tighter around alpha_c

    vector<int> P_vals;

    for (int i = 0; i < n_alpha; ++i) {

        double u = (double)i / (n_alpha - 1);
        double s = 2*u - 1;

        double a;

        if (s >= 0)
            a = alpha_c + (alpha_max - alpha_c) * pow(s, alpha_pow);
        else
            a = alpha_c + (alpha_min - alpha_c) * pow(-s, alpha_pow);

        P_vals.push_back(max(1, (int)round(a * N_spins)));
    }

    // P is an integer: remove duplicated points
    P_vals.erase(unique(P_vals.begin(), P_vals.end()), P_vals.end());

    // ── Build the list of (beta, alpha) for this run ──
    // Adaptive N_sweeps: more sweeps where the grid is finer

    vector<Job> jobs;
    double total_work = 0;

    const int    n          = (int)P_vals.size();
    const double dalpha_ref = (alpha_max - alpha_min) / (n_alpha - 1);
    const int    exp_base   = 14;
    const int    exp_max    = 18;

    for (int b = 0; b < (int)betas.size(); ++b) {
        for (int i = 0; i < n; ++i) {

            const int lo = max(i - 1, 0);
            const int hi = min(i + 1, n - 1);
            const double dalpha = (double)(P_vals[hi] - P_vals[lo]) / N_spins / (hi - lo);

            int exp_sweeps = exp_base + (int)round(log2(dalpha_ref / dalpha));
            exp_sweeps = max(exp_base, min(exp_max, exp_sweeps));

            const int N_sweeps = 1 << (exp_sweeps + 1);
            const double alpha = (double)P_vals[i] / N_spins;   // actual alpha = P/N

            jobs.push_back({b, betas[b], i, P_vals[i], alpha, k, exp_sweeps, N_sweeps});
            total_work += (double)N_sweeps * P_vals[i];          // rough cost estimate
        }
    }
    stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
        return (double)a.N_sweeps * a.P > (double)b.N_sweeps * b.P;
    });

    const int nb_jobs = (int)jobs.size();

    cout << "Run " << k + 1 << "/" << R << "  N=" << N_spins
         << "  " << betas.size() << " betas x " << n << " alphas = " << nb_jobs << " jobs"
         << "  nobits=" << (RUN_NOBITS ? "on" : "off") << endl;

    // ── Loop over the jobs ──────────────────
    auto t_all = chrono::steady_clock::now();
    double done_work = 0;

    for (int j = 0; j < nb_jobs; ++j) {

        const Job& job = jobs[j];
        auto t0 = chrono::steady_clock::now();

        run_job(job, N_spins, corruption, RUN_NOBITS, seed_offset, TALK);

        done_work += (double)job.N_sweeps * job.P;

        const double now = chrono::duration<double>(chrono::steady_clock::now() - t_all).count();
        const double dt  = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        const double frac = done_work / total_work;
        const double eta  = now * (1.0 - frac) / frac;

        cout << "[run " << k + 1 << "/" << R << "]"
             << "  job " << j + 1 << "/" << nb_jobs
             << "  beta=" << fixed << setprecision(2) << job.beta
             << "  alpha=" << setprecision(4) << job.alpha
             << "  P=" << job.P
             << "  N_sweeps=2^" << job.exp_sweeps + 1
             << "  job=" << fmt_time(dt)
             << "  progress=" << setprecision(1) << 100.0 * frac << "%"
             << "  elapsed=" << fmt_time(now)
             << "  ETA~" << fmt_time(eta) << endl;
    }

    cout << "Run " << k + 1 << " done, "
         << fmt_time(chrono::duration<double>(chrono::steady_clock::now() - t_all).count())
         << endl;

    return 0;
}