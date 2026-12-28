#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <type_traits>
#include <omp.h>

using namespace std;

#include "gsl_rng.h"
#include "gsl_math.h"
#include "gsl_sf_log.h"
#include "gsl_randist.h"

#include "main.hpp"
#include "int.hpp"

#include "hopfield_model.hpp"
#include "hopfield_nobits.hpp"
#include "hopfield_bits.hpp"

BitSet BitSet_one;

SimulationIO IO;

using BitsNeighbors = HopfieldBits;   // bitwise, neighbor-coupling formulation
using BitsOverlaps  = HopfieldBits;   // bitwise, shifted-overlap formulation

// Seeds shared by all models of a given job (same seed => same draws)
static inline unsigned long seed_graph(int run) { return 1000 + run; }
static inline unsigned long seed_init (int run) { return  123 + run; }
static inline unsigned long seed_evol (int run) { return   42 + run; }

// Per-repetition offsets (rep 0 keeps the original seeds)
static inline unsigned long seed_init_rep(int run, int rep) { return seed_init(run) + 1000003UL * rep; }
static inline unsigned long seed_evol_rep(int run, int rep) { return seed_evol(run) +    7919UL * rep; }

// Copy the graph (neighbors, non_neighbors, degrees) from src to dst
template <class Src, class Dst>
void copy_graph(const Src& src, Dst& dst) {
    dst.initNeighbors(src.getNeighbors());
    dst.initNonNeighbors(src.getNonNeighbors());
    dst.initDegrees(src.getDegrees());
}

// Time a callable (seconds). The RNG is reseeded right before the run.
template <class F>
double timed_run(gsl_rng* ran, unsigned long seed, F&& fn) {
    gsl_rng_set(ran, seed);
    auto t0 = chrono::steady_clock::now();
    fn();
    auto t1 = chrono::steady_clock::now();
    return chrono::duration<double>(t1 - t0).count();
}

// Repeat a measurement n times. For repetition i:
//   - reset(i)   restores the initial state number i (NOT timed; it also
//                records the "before evolution" snapshot),
//   - seed_of(i) gives the evolution seed of repetition i,
//   - fn         is the timed work (setup + sweeps),
//   - post(i)    records the "after evolution" snapshot (NOT timed).
// Each repetition has its own init and seed, but the same i is used for
// all 6 methods of a job, so the comparison stays paired.
template <class Reset, class SeedOf, class F, class Post>
vector<double> repeat_timed(int n, gsl_rng* ran, SeedOf&& seed_of,
                            Reset&& reset, F&& fn, Post&& post) {
    vector<double> t;
    t.reserve(n);
    for (int i = 0; i < n; ++i) {
        reset(i);
        t.push_back(timed_run(ran, seed_of(i), fn));
        post(i);
    }
    return t;
}

struct Stats { double mean, min, max, median; };

Stats compute_stats(vector<double> v) {
    sort(v.begin(), v.end());
    const size_t n = v.size();
    Stats s;
    s.min    = v.front();
    s.max    = v.back();
    s.mean   = accumulate(v.begin(), v.end(), 0.0) / n;
    s.median = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    return s;
}

void write_stats(ostream& o, const Stats& s) {
    o << s.mean << "," << s.min << "," << s.max << "," << s.median;
}

static vector<double> make_grid(double lo, double hi, double step) {
    vector<double> v;
    for (int k = 0; lo + k * step <= hi + 1e-9; ++k)
        v.push_back(round((lo + k * step) * 1e9) / 1e9);
    return v;
}

static vector<double> make_decade_grid(double lo, double hi) {
    vector<double> v;
    for (int e = -4; e <= 1; ++e)
        for (int m = 1; m <= 9; ++m) {
            const double x = round(m * pow(10.0, e) * 1e9) / 1e9;
            if (x >= lo - 1e-12 && x <= hi + 1e-12) v.push_back(x);
        }
    return v;  
}

static vector<double> make_mixed_grid(double lo, double hi) {
    vector<double> v;
    for (int e = -4; e <= -2; ++e)
        for (int m = 1; m <= 9; ++m) {
            const double x = round(m * pow(10.0, e) * 1e9) / 1e9;
            if (x >= lo - 1e-12 && x <= hi + 1e-12) v.push_back(x);
        }
    for (double x : make_grid(0.1, hi, 0.05)) v.push_back(x);
    return v;
}


int main() {
    // ── Scanned parameters ────────────────────────────────────────────────────
    const int P_min = 1, k_min = 1;   // à ajuster
      vector<int> sizes = {16, 20, 24, 28, 32};

    vector<double> alpha_vals =
        {/*0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8*/0.85};

    vector<double> rho_vals =
         {0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 
            0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1};

    vector<double> temperatures = {1}; // no need for a loop on T as the init doesn't depend on it

    const int    N_sweeps = 0;
    const int    n_rep = 9;

    const string out_path = "../../../results/Hopfield/speedup/init_times_new_bis_bis.csv";

    struct Job { int L; double alpha, temperature, rho; int run; int N_sweeps; };
    vector<Job> jobs;
    int run = 0;

    for (auto it = sizes.rbegin(); it != sizes.rend(); ++it) {
        const int L = *it;
        const int N = L * L;

        for (double alpha : alpha_vals) {
            if (int(round(N * alpha)) < P_min) continue;      // P trop petit pour cette taille
            for (double T : temperatures) {
                for (double rho : rho_vals) {
                    if (int(round(N * rho)) < k_min) continue; // k trop petit pour cette taille
                    jobs.push_back({L, alpha, T, rho, ++run, N_sweeps});
                }
            }
        }
    }

     stable_sort(
        jobs.begin(),
        jobs.end(),
        [](const Job& a, const Job& b) {
            if (a.L != b.L)
                return a.L < b.L;

            if (a.alpha != b.alpha)
                return a.alpha > b.alpha;

            if (a.rho != b.rho)
                return a.rho < b.rho;

            return a.run < b.run;
        }
    );

    const int nb_runs = jobs.size();

    // Header: 6 methods (classic = nobits, indep/shared RNG; bitwise), 4 stats each
    ofstream out(out_path);
    out << "N,rho,alpha,P,beta,k_eff,n_sweeps,n_rep";
    for (const char* m : {"classic_indep_neighbors", "classic_indep_overlaps",
                          "classic_shared_neighbors", "classic_shared_overlaps",
                          "bitwise_neighbors", "bitwise_overlaps"})
        for (const char* s : {"mean", "min", "max", "median"})
            out << ",t_" << m << "_" << s;
    out << "\n";
    out << setprecision(10);
    out.flush();

    auto start_all = chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic)
    for (int job_id = 0; job_id < nb_runs; ++job_id) {

        const Job& job = jobs[job_id];
        const int    N    = job.L * job.L;
        const double beta = 1.0 / job.temperature;
        const int    P    = static_cast<int>(round(N * job.alpha));
        const double rho  = job.rho;
        const int N_sweeps = job.N_sweeps;

        const bool save    = false;   // no disk I/O, it would bias the timings
        const int  freq    = 1;
        const int  burn_in = 0;

        gsl_rng* ran = gsl_rng_alloc(gsl_rng_gfsr4);

        #pragma omp critical(print_info)
        {
            cout << "  Run: " << job.run << "/" << nb_runs
                 << " | N=" << N
                 << " | alpha=" << job.alpha << " (P=" << P << ")"
                 << " | T=" << job.temperature
                 << " | rho=" << rho
                 << " | N_sweeps=" << N_sweeps
                 << " | thread=" << omp_get_thread_num() << '\n';
        }

        BitsNeighbors  bits_nb(N, beta, N_sweeps, P);
        BitsOverlaps   bits_ov(N, beta, N_sweeps, P);
        HopfieldNoBits classic(N, beta, N_sweeps, P);   // used for indep AND shared RNG

        using CfgT     = decay_t<decltype(bits_nb.getSpinsConfig())>;
        using CfgBitsT = decay_t<decltype(bits_nb.getSpinsConfigBits())>;

        static_assert(is_same<CfgT, vector<int>>::value,
                      "getSpinsConfig() is expected to return vector<int>");

        // ── Graph: built once, copied to the two other models ────────────────
        gsl_rng_set(ran, seed_graph(job.run));
        bits_nb.initNetwork_RegularRandom(rho, ran);
        copy_graph(bits_nb, bits_ov);
        copy_graph(bits_nb, classic);

        const int k_eff = bits_nb.getDegrees()[0];

        // ── Patterns: drawn once (same disorder for all reps) ────────────────
        gsl_rng_set(ran, seed_init_rep(job.run, 0));
        bits_nb.initSpinsBits(ran);
        bits_nb.toCanonical();
        bits_nb.initPatternsBits(ran);

        auto patterns      = bits_nb.getPatternsBitsToCanonical();
        auto patterns_bits = bits_nb.getPatternsBits();

        bits_ov.initPatternsFromConfigBits(patterns_bits);
        classic.initPatternsFromConfig(patterns);

        // ── One initial spin state per repetition ────────────────────────────
        vector<CfgT>     init_cfg(n_rep);
        vector<CfgBitsT> init_bits(n_rep);

        init_cfg[0]  = bits_nb.getSpinsConfig();
        init_bits[0] = bits_nb.getSpinsConfigBits();
        for (int i = 1; i < n_rep; ++i) {
            gsl_rng_set(ran, seed_init_rep(job.run, i));
            bits_nb.initSpinsBits(ran);
            bits_nb.toCanonical();
            init_cfg[i]  = bits_nb.getSpinsConfig();
            init_bits[i] = bits_nb.getSpinsConfigBits();
        }

        // ── Snapshots for the consistency checks (all untimed) ───────────────
        // naming: c = classic indep RNG, s = classic shared RNG, b = bitwise;
        //         n = neighbors, o = overlaps
        vector<CfgT> start_cn(n_rep), start_co(n_rep), end_cn(n_rep), end_co(n_rep);
        vector<CfgT> start_sn(n_rep), start_so(n_rep), end_sn(n_rep), end_so(n_rep);
        vector<CfgT> start_bn_cfg(n_rep), start_bo_cfg(n_rep), end_bn_cfg(n_rep), end_bo_cfg(n_rep);
        vector<CfgBitsT> start_bn_bits(n_rep), start_bo_bits(n_rep), end_bn_bits(n_rep), end_bo_bits(n_rep);

        // Reset helpers: initial state of repetition i (same i for all methods).
        auto reset_classic = [&](int i, vector<CfgT>& start) {
            classic.initSpinsFromConfig(init_cfg[i]);
            start[i] = classic.getSpinsConfig();
        };
        auto reset_cn = [&](int i) { reset_classic(i, start_cn); };
        auto reset_co = [&](int i) { reset_classic(i, start_co); };
        auto reset_sn = [&](int i) { reset_classic(i, start_sn); };
        auto reset_so = [&](int i) { reset_classic(i, start_so); };
        auto reset_nb = [&](int i) {
            bits_nb.initSpinsFromConfigBits(init_bits[i]);
            bits_nb.toCanonical();
            start_bn_cfg[i]  = bits_nb.getSpinsConfig();
            start_bn_bits[i] = bits_nb.getSpinsConfigBits();
        };
        auto reset_ov = [&](int i) {
            bits_ov.initSpinsFromConfigBits(init_bits[i]);
            bits_ov.toCanonical();
            start_bo_cfg[i]  = bits_ov.getSpinsConfig();
            start_bo_bits[i] = bits_ov.getSpinsConfigBits();
        };

        // "After evolution" snapshots
        auto post_cn = [&](int i) { end_cn[i] = classic.getSpinsConfig(); };
        auto post_co = [&](int i) { end_co[i] = classic.getSpinsConfig(); };
        auto post_sn = [&](int i) { end_sn[i] = classic.getSpinsConfig(); };
        auto post_so = [&](int i) { end_so[i] = classic.getSpinsConfig(); };
        auto post_nb = [&](int i) {
            bits_nb.toCanonical();
            end_bn_cfg[i]  = bits_nb.getSpinsConfig();
            end_bn_bits[i] = bits_nb.getSpinsConfigBits();
        };
        auto post_ov = [&](int i) {
            bits_ov.toCanonical();
            end_bo_cfg[i]  = bits_ov.getSpinsConfig();
            end_bo_bits[i] = bits_ov.getSpinsConfigBits();
        };

        auto seed_of = [&](int i) { return seed_evol_rep(job.run, i); };

        // ── 6 measurements, run in series, each repeated n_rep times ─────────
        const Stats s_cn = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_cn, [&] {
            classic.runSweepsIndependentRNG_neighbors(ran, save, freq);
        }, post_cn));
        const Stats s_co = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_co, [&] {
            classic.runSweepsIndependentRNG_overlaps(ran, save, freq);
        }, post_co));
        const Stats s_sn = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_sn, [&] {
            classic.runSweepsSharedRNG_neighbors(ran, save, freq);
        }, post_sn));
        const Stats s_so = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_so, [&] {
            classic.runSweepsSharedRNG_overlaps(ran, save, freq);
        }, post_so));
        const Stats s_bn = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_nb, [&] {
            bits_nb.runSweeps_neighbors(ran, save, freq, burn_in);
        }, post_nb));
        const Stats s_bo = compute_stats(repeat_timed(n_rep, ran, seed_of, reset_ov, [&] {
            bits_ov.runSweeps_overlaps(ran, save, freq, burn_in);
        }, post_ov));

        // ── Consistency checks (outside every timed region) ──────────────────
        // Compares two unpacked configs; prints only on failure.
        auto check_pair = [&](const char* stage, const string& label, int rep,
                              const CfgT& a, const CfgT& b) -> bool {
            const bool ok = IO.check_equality_configs(a, b, N);
            if (!ok) {
                #pragma omp critical(print_check)
                {
                    cout << "[FAILED] run " << job.run
                         << " rep " << rep
                         << " | " << stage
                         << " | " << label << "\n";
                }
            }
            return ok;
        };

        struct Named { string name; const vector<CfgT>* v; };

        // BEFORE evolution: all six models, against the reference and pairwise
        const vector<Named> starts = {
            {"classic-indep(nb)",  &start_cn},     {"classic-indep(ov)",  &start_co},
            {"classic-shared(nb)", &start_sn},     {"classic-shared(ov)", &start_so},
            {"bits(nb)",           &start_bn_cfg}, {"bits(ov)",           &start_bo_cfg}
        };

        // AFTER evolution: only bitwise and shared RNG
        const vector<Named> ends_1 = {
            {"classic-shared(nb)", &end_sn},     {"classic-shared(ov)", &end_so},
            {"bits(nb)",           &end_bn_cfg}, {"bits(ov)",           &end_bo_cfg}
        };

        const vector<Named> ends_2 = {
            {"classic-indep(nb)", &end_cn},     {"classic-indep(ov)", &end_co},
        };

        bool all_ok_before = true;
        bool all_ok_after  = true;

        for (int i = 0; i < n_rep; ++i) {
            for (size_t a = 0; a < starts.size(); ++a) {
                all_ok_before &= check_pair("before", starts[a].name + " vs init", i,
                                            (*starts[a].v)[i], init_cfg[i]);
                for (size_t b = a + 1; b < starts.size(); ++b)
                    all_ok_before &= check_pair("before", starts[a].name + " vs " + starts[b].name, i,
                                                (*starts[a].v)[i], (*starts[b].v)[i]);
            }
            for (size_t a = 0; a < ends_1.size(); ++a)
                for (size_t b = a + 1; b < ends_1.size(); ++b)
                    all_ok_after &= check_pair("after shared RNG", ends_1[a].name + " vs " + ends_1[b].name, i,
                                               (*ends_1[a].v)[i], (*ends_1[b].v)[i]);
            for (size_t a = 0; a < ends_2.size(); ++a)
                for (size_t b = a + 1; b < ends_2.size(); ++b)
                    all_ok_after &= check_pair("after indep RNG", ends_2[a].name + " vs " + ends_2[b].name, i,
                                               (*ends_2[a].v)[i], (*ends_2[b].v)[i]);
        }

        #pragma omp critical(print_check)
        {
            if (all_ok_before) cout << "=== IDENTICAL CONFIGS (before evolution, all 6) | run " << job.run << " ===\n";
            if (all_ok_after) cout << "=== IDENTICAL CONFIGS after evolution (shared RNG + bits agree; indep RNG nb = ov) | run " << job.run << " ===\n";
    
        }

        #pragma omp critical(write_csv)
        {
            out << N << "," << rho << "," << job.alpha << "," << P << "," << beta << ","
                << k_eff << "," << N_sweeps << "," << n_rep << ",";
            write_stats(out, s_cn); out << ",";
            write_stats(out, s_co); out << ",";
            write_stats(out, s_sn); out << ",";
            write_stats(out, s_so); out << ",";
            write_stats(out, s_bn); out << ",";
            write_stats(out, s_bo); out << "\n";
            out.flush();

            cout << "Run " << job.run << "/" << nb_runs
                 << " (alpha=" << job.alpha << ", N=" << N << ", P=" << P
                 << ", k=" << k_eff << ", beta=" << beta << ", rho=" << rho << ")"
                 << " median: indep[nb=" << s_cn.median << "s, ov=" << s_co.median << "s]"
                 << " shared[nb=" << s_sn.median << "s, ov=" << s_so.median << "s]"
                 << " bitwise[nb=" << s_bn.median << "s, ov=" << s_bo.median << "s]\n";
        }

        gsl_rng_free(ran);
    }

    auto end_all = chrono::steady_clock::now();
    cout << "\nTotal wall time: "
         << chrono::duration<double>(end_all - start_all).count() << " s\n";
    return 0;
}
