// speedup_fine.cpp
//
// Fine-grid benchmark "neighbors vs overlaps" for the three methods
// (nobits_indep, nobits_shared, bits), driven by the outputs of fit_boundary.py
// on the preliminary run, read for EACH method:
//   - init_times_<kind>.csv : t0(N, rho, alpha) (initialisation time, averaged over beta)
//   - boundary_<kind>.csv   : line c1*rho >= c2*alpha + c3 (overlaps wins) per (N, beta)
//
// For each (N, beta) of the fine grid:
//   1) the boundary is the one of the preliminary run if beta exists there;
//      otherwise, the mean of the boundaries of the two surrounding betas
//      (nearest beta if out of the preliminary range);
//   2) each (rho, alpha) cell is classified by side of the boundary;
//   3) a cell is "near the boundary" if, within a window of +-near_rho cells
//      along rho and +-near_alpha cells along alpha, one cell lies on the other
//      side (or if the side is unknown): BOTH algorithms are timed there;
//   4) elsewhere, only the algorithm predicted to be faster is timed.
// Steps 1-4 are done separately for each method (its own boundary), but every
// method of a given cell runs in the same job, on the same graph, patterns,
// initial states and evolution seeds, in series (as in speedup.cpp).
//
// A single job.N_sweeps is used: t0 is known from the preliminary run, so
//   t1 = (t_median - t0) / job.N_sweeps.

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <map>
#include <memory>
#include <limits>
#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>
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

static const double NaN = numeric_limits<double>::quiet_NaN();

// ─────────────────────────────────────────────────────────────────────────────
// Seeds (same convention as speedup.cpp)
static inline unsigned long seed_graph(int run) { return 1000 + run; }
static inline unsigned long seed_init (int run) { return  123 + run; }
static inline unsigned long seed_evol (int run) { return   42 + run; }
static inline unsigned long seed_init_rep(int run, int rep) { return seed_init(run) + 1000003UL * rep; }
static inline unsigned long seed_evol_rep(int run, int rep) { return seed_evol(run) +    7919UL * rep; }

template <class Src, class Dst>
void copy_graph(const Src& src, Dst& dst) {
    dst.initNeighbors(src.getNeighbors());
    dst.initNonNeighbors(src.getNonNeighbors());
    dst.initDegrees(src.getDegrees());
}

template <class F>
double timed_run(gsl_rng* ran, unsigned long seed, F&& fn) {
    gsl_rng_set(ran, seed);
    auto t0 = chrono::steady_clock::now();
    fn();
    auto t1 = chrono::steady_clock::now();
    return chrono::duration<double>(t1 - t0).count();
}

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

struct Stats { double mean = NaN, min = NaN, max = NaN, median = NaN; };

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

// ─────────────────────────────────────────────────────────────────────────────
// Minimal CSV reading (pandas writes NaN as an empty field)

static bool close_to(double a, double b) {
    return fabs(a - b) <= 1e-4 * max({1.0, fabs(a), fabs(b)});
}

static string trim(const string& s) {
    size_t i = s.find_first_not_of(" \t\r\n");
    size_t j = s.find_last_not_of(" \t\r\n");
    return (i == string::npos) ? string() : s.substr(i, j - i + 1);
}

static double to_double(const string& s) {
    const string t = trim(s);
    if (t.empty()) return NaN;
    char* end = nullptr;
    const double v = strtod(t.c_str(), &end);
    return (end == t.c_str()) ? NaN : v;
}

struct Csv {
    vector<string> header;
    vector<vector<string>> rows;

    int col(const string& name, bool required = true) const {
        for (size_t k = 0; k < header.size(); ++k)
            if (header[k] == name) return int(k);
        if (required) throw runtime_error("missing column: " + name);
        return -1;
    }
    double get(size_t r, int c) const {
        if (c < 0 || c >= int(rows[r].size())) return NaN;
        return to_double(rows[r][c]);
    }
};

static vector<string> split_line(const string& line) {
    vector<string> out;
    string field;
    stringstream ss(line);
    while (getline(ss, field, ',')) out.push_back(trim(field));
    if (!line.empty() && line.back() == ',') out.push_back("");
    return out;
}

Csv read_csv(const string& path) {
    ifstream in(path);
    if (!in) throw runtime_error("cannot open " + path);
    Csv t;
    string line;
    if (!getline(in, line)) throw runtime_error("empty file: " + path);
    t.header = split_line(line);
    while (getline(in, line))
        if (!trim(line).empty()) t.rows.push_back(split_line(line));
    return t;
}

// ─────────────────────────────────────────────────────────────────────────────
// Boundary: a*rho - b*alpha - c >= 0  <=>  overlaps wins (t1_nb >= t1_ov)

enum class Regime { Line, AllOverlaps, AllNeighbors, Unknown };

struct Boundary { Regime regime = Regime::Unknown; double a = NaN, b = NaN, c = NaN; };

// +1: overlaps faster, -1: neighbors faster, 0: unknown
static int side_of(const Boundary& B, double rho, double alpha) {
    switch (B.regime) {
        case Regime::Line:         return (B.a * rho - B.b * alpha - B.c >= 0) ? +1 : -1;
        case Regime::AllOverlaps:  return +1;
        case Regime::AllNeighbors: return -1;
        default:                   return 0;
    }
}

using BoundaryTable = map<int, vector<pair<double, Boundary>>>;   // N -> (beta, boundary) sorted by beta

BoundaryTable read_boundaries(const string& path) {
    const Csv t = read_csv(path);
    const int cN = t.col("N"), cB = t.col("beta");
    const int ca = t.col("c1_unit"), cb = t.col("c2_unit"), cc = t.col("c3_unit");
    const int cno = t.col("n_overlaps_wins", false), cnn = t.col("n_neighbors_wins", false);

    BoundaryTable out;
    for (size_t r = 0; r < t.rows.size(); ++r) {
        Boundary B;
        B.a = t.get(r, ca); B.b = t.get(r, cb); B.c = t.get(r, cc);
        if (isfinite(B.a) && isfinite(B.b) && isfinite(B.c)) {
            B.regime = Regime::Line;
        } else {
            // single regime: only identifiable if fit_boundary filled the counts
            const double no = t.get(r, cno), nn = t.get(r, cnn);
            if (isfinite(no) && isfinite(nn)) {
                if (no > 0 && nn == 0) B.regime = Regime::AllOverlaps;
                if (nn > 0 && no == 0) B.regime = Regime::AllNeighbors;
            }
        }
        out[int(lround(t.get(r, cN)))].push_back({t.get(r, cB), B});
    }
    for (auto& kv : out)
        sort(kv.second.begin(), kv.second.end(),
             [](const pair<double, Boundary>& x, const pair<double, Boundary>& y) { return x.first < y.first; });
    return out;
}

struct BetaPlan { Boundary lo, hi; double beta_lo, beta_hi; const char* source; };

BetaPlan plan_for_beta(const vector<pair<double, Boundary>>& v, double beta) {
    for (const auto& p : v)
        if (close_to(p.first, beta)) return {p.second, p.second, p.first, p.first, "exact"};
    if (beta < v.front().first) return {v.front().second, v.front().second, v.front().first, v.front().first, "nearest"};
    if (beta > v.back().first)  return {v.back().second,  v.back().second,  v.back().first,  v.back().first,  "nearest"};
    size_t k = 0;
    while (!(v[k].first < beta && beta < v[k + 1].first)) ++k;
    return {v[k].second, v[k + 1].second, v[k].first, v[k + 1].first, "mean"};
}

// Side predicted for a cell. Two lines: mean of the (unit) coefficients.
// Otherwise (one beta with a single/unknown regime): agreement of both, else unknown.
// Side predicted for a cell. Two lines: (unit) coefficients linearly interpolated in beta.
// Otherwise (one beta with a single/unknown regime): agreement of both, else unknown.
static int side_planned(const BetaPlan& P, double beta, double rho, double alpha) {
    if (P.lo.regime == Regime::Line && P.hi.regime == Regime::Line) {
        // weight of the upper beta (0 if beta is exact or out of range)
        const double w = (P.beta_hi != P.beta_lo)
                             ? (beta - P.beta_lo) / (P.beta_hi - P.beta_lo) : 0.0;
        Boundary m;
        m.regime = Regime::Line;
        m.a = (1 - w) * P.lo.a + w * P.hi.a;
        m.b = (1 - w) * P.lo.b + w * P.hi.b;
        m.c = (1 - w) * P.lo.c + w * P.hi.c;
        return side_of(m, rho, alpha);
    }
    const int s1 = side_of(P.lo, rho, alpha), s2 = side_of(P.hi, rho, alpha);
    return (s1 == s2) ? s1 : 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Init times: t0(rho, alpha) per N, bilinear interpolation on the preliminary grid

struct InitGrid {
    vector<double> rho, alpha;          // sorted
    vector<double> t0_nb, t0_ov;        // index i_rho * n_alpha + i_alpha
};

static vector<double> unique_sorted(vector<double> x) {
    sort(x.begin(), x.end());
    vector<double> u;
    for (double v : x)
        if (isfinite(v) && (u.empty() || !close_to(u.back(), v))) u.push_back(v);
    return u;
}

static int index_of(const vector<double>& x, double v) {
    for (size_t k = 0; k < x.size(); ++k)
        if (close_to(x[k], v)) return int(k);
    return -1;
}

map<int, InitGrid> read_init(const string& path) {
    const Csv t = read_csv(path);
    const int cN = t.col("N"), cr = t.col("rho"), ca = t.col("alpha");
    const int cnb = t.col("t0_nb"), cov = t.col("t0_ov");

    map<int, vector<size_t>> rows_of;
    for (size_t r = 0; r < t.rows.size(); ++r) rows_of[int(lround(t.get(r, cN)))].push_back(r);

    map<int, InitGrid> out;
    for (const auto& kv : rows_of) {
        InitGrid g;
        vector<double> rr, aa;
        for (size_t r : kv.second) { rr.push_back(t.get(r, cr)); aa.push_back(t.get(r, ca)); }
        g.rho = unique_sorted(rr);
        g.alpha = unique_sorted(aa);
        g.t0_nb.assign(g.rho.size() * g.alpha.size(), NaN);
        g.t0_ov.assign(g.rho.size() * g.alpha.size(), NaN);
        for (size_t r : kv.second) {
            const int i = index_of(g.rho, t.get(r, cr)), j = index_of(g.alpha, t.get(r, ca));
            if (i < 0 || j < 0) continue;
            g.t0_nb[i * g.alpha.size() + j] = t.get(r, cnb);
            g.t0_ov[i * g.alpha.size() + j] = t.get(r, cov);
        }
        out[kv.first] = g;
    }
    return out;
}

static void bracket(const vector<double>& x, double v, int& i0, int& i1, double& w) {
    if (x.size() == 1 || v <= x.front()) { i0 = i1 = 0; w = 0; return; }
    if (v >= x.back()) { i0 = i1 = int(x.size()) - 1; w = 0; return; }
    i1 = int(upper_bound(x.begin(), x.end(), v) - x.begin());
    i0 = i1 - 1;
    w  = (v - x[i0]) / (x[i1] - x[i0]);
}

// Bilinear (clamped outside the grid); NaN corners are skipped,
// last resort: nearest finite value.
static double interp_t0(const InitGrid& g, const vector<double>& f, double rho, double alpha) {
    int r0, r1, a0, a1;
    double wr, wa;
    bracket(g.rho, rho, r0, r1, wr);
    bracket(g.alpha, alpha, a0, a1, wa);
    const size_t na = g.alpha.size();
    const int    ri[2] = {r0, r1}, ai[2] = {a0, a1};
    const double rw[2] = {1 - wr, wr}, aw[2] = {1 - wa, wa};
    double num = 0, den = 0;
    for (int x = 0; x < 2; ++x)
        for (int y = 0; y < 2; ++y) {
            const double w = rw[x] * aw[y], val = f[ri[x] * na + ai[y]];
            if (w > 0 && isfinite(val)) { num += w * val; den += w; }
        }
    if (den > 0) return num / den;

    double best = NaN, dmin = numeric_limits<double>::infinity();
    for (size_t i = 0; i < g.rho.size(); ++i)
        for (size_t j = 0; j < na; ++j) {
            const double val = f[i * na + j];
            const double d = hypot(g.rho[i] - rho, g.alpha[j] - alpha);
            if (isfinite(val) && d < dmin) { dmin = d; best = val; }
        }
    return best;
}

// ─────────────────────────────────────────────────────────────────────────────
// Single regime over the whole preliminary grid (boundary = NaN, winner unknown):
// infer the winner from the displacement of the boundary over the other betas.
//
// f(T) = fraction of the preliminary (rho, alpha) grid where overlaps wins,
// computed for every beta with a fitted line, then interpolated (if the beta is
// bracketed by fitted betas) or linearly extrapolated from the two nearest
// fitted betas on the same side, in T = 1/beta (the scanned variable).
//   f >= f_hi -> overlaps everywhere ; f <= f_lo -> neighbors everywhere ;
//   otherwise the trend is not clear: stays Unknown (both algorithms timed).

static double overlaps_fraction(const Boundary& B, const InitGrid& g) {
    long n = 0, n_ov = 0;
    for (double r : g.rho)
        for (double a : g.alpha) { ++n; n_ov += (side_of(B, r, a) > 0); }
    return n ? double(n_ov) / n : NaN;
}

static void infer_single_regimes(BoundaryTable& bt, const map<int, InitGrid>& init,
                                 double f_lo, double f_hi) {
    for (auto& kv : bt) {
        const auto it = init.find(kv.first);
        if (it == init.end()) continue;
        auto& v = kv.second;

        // fitted betas only (inferred ones are never used to infer others)
        vector<double> T_line, f_line;
        for (const auto& p : v)
            if (p.second.regime == Regime::Line) {
                T_line.push_back(1.0 / p.first);
                f_line.push_back(overlaps_fraction(p.second, it->second));
            }
        if (T_line.empty()) continue;
        // sort by T
        vector<size_t> idx(T_line.size());
        iota(idx.begin(), idx.end(), 0);
        sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return T_line[x] < T_line[y]; });
        vector<double> T, f;
        for (size_t k : idx) { T.push_back(T_line[k]); f.push_back(f_line[k]); }

        for (auto& p : v) {
            if (p.second.regime != Regime::Unknown) continue;
            const double t = 1.0 / p.first;
            const size_t m = T.size();
            const size_t up = size_t(upper_bound(T.begin(), T.end(), t) - T.begin());   // first T > t
            double fe;
            if (m == 1)            fe = f[0];
            else if (up == 0)      fe = f[0] + (f[1] - f[0]) * (t - T[0]) / (T[1] - T[0]);
            else if (up == m)      fe = f[m - 1] + (f[m - 1] - f[m - 2]) * (t - T[m - 1]) / (T[m - 1] - T[m - 2]);
            else                   fe = f[up - 1] + (f[up] - f[up - 1]) * (t - T[up - 1]) / (T[up] - T[up - 1]);

            const char* res = "unknown (both timed)";
            if (fe >= f_hi)      { p.second.regime = Regime::AllOverlaps;  res = "overlaps everywhere"; }
            else if (fe <= f_lo) { p.second.regime = Regime::AllNeighbors; res = "neighbors everywhere"; }
            cout << "[infer] N=" << kv.first << " beta=" << p.first
                 << ": no boundary, overlaps fraction extrapolated = " << fe << " -> " << res << "\n";
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────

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

// Methods, in the order of speedup.cpp
enum K { K_INDEP = 0, K_SHARED = 1, K_BITS = 2, NK = 3 };
static const char* kind_name[NK]   = {"nobits_indep", "nobits_shared", "bits"};
static const char* kind_prefix[NK] = {"classic_indep", "classic_shared", "bitwise"};

int main() {
    // ── Parameters ────────────────────────────────────────────────────────────
    // Methods to run (each needs init_times_<kind>.csv and boundary_<kind>.csv)
    const bool use_kind[NK] = {true, true, true};   // nobits_indep, nobits_shared, bits

    const string res_dir  = "../../../results/Hopfield/speedup/";
    const string out_path = res_dir + "speedup_fine.csv";

    // Fine grid

    const int P_min = 1, k_min = 1;   // à ajuster
    vector<int>    sizes        = {16, 20, 24, 28, 32};
    vector<double> alpha_vals = make_mixed_grid(0.001, 1.0);
    vector<double> rho_vals   = make_mixed_grid(0.001, 1.0);
    vector<double> temperatures = make_decade_grid(0.01, 10);

    // "Near the boundary": half-width of the window, in number of fine cells
    //   *_exact : beta present in the preliminary run (or nearest, out of range)
    //   *_mean  : beta absent, boundary = mean of the two surrounding betas
    const int near_rho_exact   = 2;
    const int near_alpha_exact = 4;
    const int near_rho_mean    = 4;
    const int near_alpha_mean  = 8;

    // A single number of sweeps (t0 known from the preliminary run)
    const int    L_min       = sizes.front();   // 16 -> N_min = 256
    const int    N_min       = L_min * L_min;
    const int    min_sweeps  = 16;           
    const double sweep_power = 1;

    // Number of sweeps to benchmark
    const int base_sweeps = 1 <<10;
    const int    n_rep = 7;

    // Single-regime betas: thresholds on the extrapolated overlaps fraction
    const bool   infer_single = true;
    const double infer_f_lo   = 0.25;   // <= : neighbors everywhere
    const double infer_f_hi   = 0.75;   // >= : overlaps everywhere

    const bool print_maps = true;    // map of the plan per (method, N, beta)
    const bool dry_run    = false;   // true: print the plan only, run nothing

    sort(alpha_vals.begin(), alpha_vals.end());
    sort(rho_vals.begin(), rho_vals.end());

    // ── Preliminary results, per method ──────────────────────────────────────
    BoundaryTable      boundaries[NK];
    map<int, InitGrid> init[NK];
    for (int k = 0; k < NK; ++k) {
        if (!use_kind[k]) continue;
        const string ip = res_dir + "init_times_" + kind_name[k] + ".csv";
        const string bp = res_dir + "boundary_"   + kind_name[k] + ".csv";
        try {
            boundaries[k] = read_boundaries(bp);
            init[k]       = read_init(ip);
            cout << "[" << kind_name[k] << "] read " << bp << " and " << ip << "\n";
            if (infer_single) infer_single_regimes(boundaries[k], init[k], infer_f_lo, infer_f_hi);
        } catch (const exception& e) {
            cerr << "Error [" << kind_name[k] << "]: " << e.what() << "\n";
            return 1;
        }
    }

    // ── Plan ──────────────────────────────────────────────────────────────────
   // Requiert <algorithm>, <cmath>, et : N_min-compatible base_sweeps, sweep_power, min_sweeps
    struct Job {
        int L; double alpha, temperature, rho; int run; int N_sweeps;
        // per method
        bool do_nb[NK], do_ov[NK], near[NK]; int side[NK]; const char* source[NK];
        double t0_nb[NK], t0_ov[NK];
    };
    // Frontières d'un couple (L, T) sur la grille (rho, alpha)
    struct Plan {
        double T;
        vector<vector<int>>  side[NK];
        vector<vector<char>> near[NK];
        const char*          source[NK] = {"", "", ""};
    };

    vector<Job> jobs;
    int run = 0;
    long n_both[NK] = {0}, n_nb_only[NK] = {0}, n_ov_only[NK] = {0};
    const int nr = int(rho_vals.size()), na = int(alpha_vals.size());

    // sizes est supposé trié par ordre croissant : les plus gros jobs passent en premier
    for (auto it = sizes.rbegin(); it != sizes.rend(); ++it) {
        const int    L     = *it;
        const int    N     = L * L;
        const double scale = std::pow(static_cast<double>(N_min) / N, sweep_power);

        for (int k = 0; k < NK; ++k)
            if (use_kind[k] && (!boundaries[k].count(N) || !init[k].count(N))) {
                cerr << "Error [" << kind_name[k] << "]: N=" << N << " missing from the preliminary files\n";
                return 1;
            }

        // 1) un plan par température
        vector<Plan> plans;
        plans.reserve(temperatures.size());

        for (double T : temperatures) {
            const double beta = 1.0 / T;
            Plan pl;
            pl.T = T;

            for (int k = 0; k < NK; ++k) {
                pl.side[k].assign(nr, vector<int>(na, 0));
                pl.near[k].assign(nr, vector<char>(na, 0));
                if (!use_kind[k]) continue;

                const BetaPlan P = plan_for_beta(boundaries[k].at(N), beta);
                pl.source[k] = P.source;
                const bool is_mean    = (P.beta_lo != P.beta_hi);
                const int  near_rho   = is_mean ? near_rho_mean   : near_rho_exact;
                const int  near_alpha = is_mean ? near_alpha_mean : near_alpha_exact;

                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < na; ++j)
                        pl.side[k][i][j] = side_planned(P, beta, rho_vals[i], alpha_vals[j]);

                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < na; ++j) {
                        bool nr_ = (pl.side[k][i][j] == 0);
                        for (int di = -near_rho; di <= near_rho && !nr_; ++di)
                            for (int dj = -near_alpha; dj <= near_alpha && !nr_; ++dj) {
                                const int ii = i + di, jj = j + dj;
                                if (ii >= 0 && ii < nr && jj >= 0 && jj < na && pl.side[k][ii][jj] != pl.side[k][i][j])
                                    nr_ = true;
                            }
                        pl.near[k][i][j] = nr_;
                    }

                if (print_maps) {
                    cout << "\n[" << kind_name[k] << "] N=" << N << " beta=" << beta << " (" << P.source;
                    if (is_mean) cout << " of beta=" << P.beta_lo << " and " << P.beta_hi;
                    else         cout << ": beta=" << P.beta_lo;
                    cout << ", window +-" << near_rho << " rho, +-" << near_alpha
                         << " alpha)  B=both, o=overlaps, n=neighbors; rows=alpha (top=max), cols=rho\n";
                    for (int j = na - 1; j >= 0; --j) {
                        cout << "  " << setw(6) << alpha_vals[j] << " ";
                        for (int i = 0; i < nr; ++i)
                            cout << (pl.near[k][i][j] ? 'B' : (pl.side[k][i][j] > 0 ? 'o' : 'n'));
                        cout << "\n";
                    }
                }
            }
            plans.push_back(std::move(pl));
        }

        // 2) jobs : alpha -> T -> rho -> sweeps
        for (int j = 0; j < na; ++j){
            for (const Plan& pl : plans){
                for (int i = 0; i < nr; ++i){
                    if (int(round(N * alpha_vals[j])) < P_min) continue;
                    if (int(round(N * rho_vals[i]))   < k_min) continue;
                    const int scaled_sw = static_cast<int>(std::round(base_sweeps * scale));

                    Job job;
                    job.L = L; job.alpha = alpha_vals[j]; job.temperature = pl.T; job.rho = rho_vals[i];
                    job.run = ++run;
                    job.N_sweeps = std::max(min_sweeps, scaled_sw);

                    for (int k = 0; k < NK; ++k) {
                        job.near[k]   = pl.near[k][i][j];
                        job.side[k]   = pl.side[k][i][j];
                        job.source[k] = pl.source[k];
                        job.do_nb[k]  = use_kind[k] && (job.near[k] || job.side[k] < 0);
                        job.do_ov[k]  = use_kind[k] && (job.near[k] || job.side[k] > 0);
                        job.t0_nb[k]  = use_kind[k] ? interp_t0(init[k].at(N), init[k].at(N).t0_nb, job.rho, job.alpha) : NaN;
                        job.t0_ov[k]  = use_kind[k] ? interp_t0(init[k].at(N), init[k].at(N).t0_ov, job.rho, job.alpha) : NaN;
                        if (!use_kind[k]) continue;
                        if (job.do_nb[k] && job.do_ov[k]) ++n_both[k];
                        else if (job.do_nb[k])            ++n_nb_only[k];
                        else                              ++n_ov_only[k];
                    }
                    jobs.push_back(job);
                }   
            }   
        }       
    }          

    const int nb_runs = int(jobs.size());
    long meas_tot = 0, meas_max = 0;
    cout << "\n=============== \n"
         << "Plan: " << nb_runs << " cells\n";
    for (int k = 0; k < NK; ++k) {
        if (!use_kind[k]) continue;
        const long m = 2 * n_both[k] + n_nb_only[k] + n_ov_only[k];
        meas_tot += m;
        meas_max += 2L * nb_runs;
        cout << "  [" << setw(13) << kind_name[k] << "] both: " << n_both[k]
             << " | neighbors only: " << n_nb_only[k] << " | overlaps only: " << n_ov_only[k]
             << " | measurements: " << m << " / " << 2L * nb_runs
             << " (" << fixed << setprecision(1) << 100.0 * m / (2.0 * nb_runs) << "%)\n"
             << defaultfloat << setprecision(6);
    }
    cout << "  total measurements: " << meas_tot << " / " << meas_max << " (" << fixed << setprecision(1)
         << 100.0 * meas_tot / double(max(1L, meas_max)) << "%)\n" << defaultfloat << setprecision(6)
         << "==============="<<endl;
    if (dry_run) return 0;

    // ── Output: same 6 time columns as speedup.cpp + plan / t0 / t1 per method ─
    ofstream out(out_path);
    if (!out) { cerr << "cannot write " << out_path << "\n"; return 1; }
    out << "N,rho,alpha,P,beta,k_eff,job.N_sweeps,n_rep";
    for (int k = 0; k < NK; ++k)
        for (const char* m : {"neighbors", "overlaps"})
            for (const char* s : {"mean", "min", "max", "median"})
                out << ",t_" << kind_prefix[k] << "_" << m << "_" << s;
    for (int k = 0; k < NK; ++k) {
        const string p = kind_name[k];
        out << "," << p << "_beta_source," << p << "_near_boundary," << p << "_predicted,"
            << p << "_t0_neighbors," << p << "_t0_overlaps,"
            << p << "_t1_neighbors," << p << "_t1_overlaps," << p << "_winner";
    }
    out << "\n" << setprecision(10);
    out.flush();

    auto start_all = chrono::steady_clock::now();

    #pragma omp parallel for schedule(dynamic)
    for (int job_id = 0; job_id < nb_runs; ++job_id) {

        const Job& job = jobs[job_id];
        const int    N    = job.L * job.L;
        const double beta = 1.0 / job.temperature;
        const int    P    = static_cast<int>(round(N * job.alpha));
        const double rho  = job.rho;

        const bool save    = false;
        const int  freq    = 1;
        const int  burn_in = 0;

        gsl_rng* ran = gsl_rng_alloc(gsl_rng_gfsr4);

        // ── Models (bits_nb always: it builds graph, patterns, initial states) ─
        HopfieldBits bits_nb(N, beta, job.N_sweeps, P);
        unique_ptr<HopfieldBits>   bits_ov;
        unique_ptr<HopfieldNoBits> classic;    // used for indep AND shared RNG
        const bool need_classic = job.do_nb[K_INDEP] || job.do_ov[K_INDEP] ||
                                  job.do_nb[K_SHARED] || job.do_ov[K_SHARED];

        using CfgT     = decay_t<decltype(bits_nb.getSpinsConfig())>;
        using CfgBitsT = decay_t<decltype(bits_nb.getSpinsConfigBits())>;

        gsl_rng_set(ran, seed_graph(job.run));
        bits_nb.initNetwork_RegularRandom(rho, ran);
        if (job.do_ov[K_BITS]) {
            bits_ov.reset(new HopfieldBits(N, beta, job.N_sweeps, P));
            copy_graph(bits_nb, *bits_ov);
        }
        if (need_classic) {
            classic.reset(new HopfieldNoBits(N, beta, job.N_sweeps, P));
            copy_graph(bits_nb, *classic);
        }
        const int k_eff = bits_nb.getDegrees()[0];

        gsl_rng_set(ran, seed_init_rep(job.run, 0));
        bits_nb.initSpinsBits(ran);
        bits_nb.toCanonical();
        bits_nb.initPatternsBits(ran);

        auto patterns      = bits_nb.getPatternsBitsToCanonical();
        auto patterns_bits = bits_nb.getPatternsBits();
        if (bits_ov) bits_ov->initPatternsFromConfigBits(patterns_bits);
        if (classic) classic->initPatternsFromConfig(patterns);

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

        auto seed_of = [&](int i) { return seed_evol_rep(job.run, i); };

        // start / end snapshots [method][0=nb, 1=ov][rep], all untimed
        vector<CfgT> start[NK][2], end_[NK][2];
        for (int k = 0; k < NK; ++k)
            for (int o = 0; o < 2; ++o) { start[k][o].resize(n_rep); end_[k][o].resize(n_rep); }

        // One measurement: method k, formulation ov (false = neighbors)
        auto measure = [&](int k, bool ov) -> Stats {
            vector<CfgT>& st = start[k][ov];
            vector<CfgT>& en = end_[k][ov];
            if (k == K_BITS) {
                HopfieldBits& m = ov ? *bits_ov : bits_nb;
                return compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { m.initSpinsFromConfigBits(init_bits[i]); m.toCanonical(); st[i] = m.getSpinsConfig(); },
                    [&] { if (ov) m.runSweeps_overlaps(ran, save, freq, burn_in);
                          else    m.runSweeps_neighbors(ran, save, freq, burn_in); },
                    [&](int i) { m.toCanonical(); en[i] = m.getSpinsConfig(); }));
            }
            return compute_stats(repeat_timed(n_rep, ran, seed_of,
                [&](int i) { classic->initSpinsFromConfig(init_cfg[i]); st[i] = classic->getSpinsConfig(); },
                [&] {
                    if (k == K_INDEP) { if (ov) classic->runSweepsIndependentRNG_overlaps(ran, save, freq);
                                        else    classic->runSweepsIndependentRNG_neighbors(ran, save, freq); }
                    else              { if (ov) classic->runSweepsSharedRNG_overlaps(ran, save, freq);
                                        else    classic->runSweepsSharedRNG_neighbors(ran, save, freq); } },
                [&](int i) { en[i] = classic->getSpinsConfig(); }));
        };

        // ── Measurements, in series, same order as speedup.cpp ───────────────
        Stats s[NK][2];   // NaN if not measured
        for (int k = 0; k < NK; ++k) {
            if (job.do_nb[k]) s[k][0] = measure(k, false);
            if (job.do_ov[k]) s[k][1] = measure(k, true);
        }

        // ── Consistency checks (outside every timed region) ──────────────────
        auto check = [&](const char* stage, int ka, int oa, int kb, int ob, int i, const CfgT& a, const CfgT& b) {
            if (!IO.check_equality_configs(a, b, N)) {
                #pragma omp critical(print_check)
                cout << "[FAILED] run " << job.run << " rep " << i << " | " << stage << " | "
                     << kind_name[ka] << (oa ? "(ov)" : "(nb)") << " vs "
                     << kind_name[kb] << (ob ? "(ov)" : "(nb)") << "\n";
            }
        };
        auto ran_ = [&](int k, int o) { return o ? job.do_ov[k] : job.do_nb[k]; };
        for (int i = 0; i < n_rep; ++i) {
            // before evolution: every measured model starts from init_cfg[i]
            for (int k = 0; k < NK; ++k)
                for (int o = 0; o < 2; ++o)
                    if (ran_(k, o)) check("before", k, o, k, o, i, start[k][o][i], init_cfg[i]);
            // after evolution: shared RNG and bits must all agree
            const int grp[4][2] = {{K_SHARED, 0}, {K_SHARED, 1}, {K_BITS, 0}, {K_BITS, 1}};
            for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                    if (ran_(grp[a][0], grp[a][1]) && ran_(grp[b][0], grp[b][1]))
                        check("after shared RNG", grp[a][0], grp[a][1], grp[b][0], grp[b][1], i,
                              end_[grp[a][0]][grp[a][1]][i], end_[grp[b][0]][grp[b][1]][i]);
            // independent RNG: nb vs ov
            if (ran_(K_INDEP, 0) && ran_(K_INDEP, 1))
                check("after indep RNG", K_INDEP, 0, K_INDEP, 1, i, end_[K_INDEP][0][i], end_[K_INDEP][1][i]);
        }

        // ── t1 and winner, per method ────────────────────────────────────────
        double t1[NK][2];
        const char* winner[NK];
        const char* predicted[NK];
        for (int k = 0; k < NK; ++k) {
            t1[k][0] = (s[k][0].median - job.t0_nb[k]) / job.N_sweeps;
            t1[k][1] = (s[k][1].median - job.t0_ov[k]) / job.N_sweeps;
            predicted[k] = !use_kind[k] ? "" : job.side[k] > 0 ? "overlaps" : (job.side[k] < 0 ? "neighbors" : "unknown");
            if (!use_kind[k])                     winner[k] = "";
            else if (job.do_nb[k] && job.do_ov[k]) {
                if (isfinite(t1[k][0]) && isfinite(t1[k][1])) winner[k] = (t1[k][0] >= t1[k][1]) ? "overlaps" : "neighbors";
                else winner[k] = (s[k][0].median >= s[k][1].median) ? "overlaps" : "neighbors";
            } else winner[k] = job.do_ov[k] ? "overlaps" : "neighbors";
        }

        #pragma omp critical(write_csv)
        {
            out << N << "," << rho << "," << job.alpha << "," << P << "," << beta << ","
                << k_eff << "," << job.N_sweeps << "," << n_rep;
            for (int k = 0; k < NK; ++k)
                for (int o = 0; o < 2; ++o) { out << ","; write_stats(out, s[k][o]); }
            for (int k = 0; k < NK; ++k)
                out << "," << job.source[k] << "," << int(job.near[k]) << "," << predicted[k]
                    << "," << job.t0_nb[k] << "," << job.t0_ov[k]
                    << "," << t1[k][0] << "," << t1[k][1] << "," << winner[k];
            out << "\n";
            out.flush();

            cout << "Run " << job.run << "/" << nb_runs
                 << " (N=" << N << ", rho=" << rho << ", alpha=" << job.alpha << ", beta=" << beta
                 << ", k=" << k_eff << ") median:";
            for (int k = 0; k < NK; ++k) {
                if (!use_kind[k]) continue;
                cout << " " << kind_name[k] << (job.near[k] ? "*" : "")
                     << "[nb-t0=" << s[k][0].median - job.t0_nb[k] << "s"
                     << ", ov-t0=" << s[k][1].median - job.t0_ov[k] << "s"
                     << " -> " << winner[k] << "]";
            }
            cout << " | thread=" << omp_get_thread_num() << "\n";
        }

        gsl_rng_free(ran);
    }

    auto end_all = chrono::steady_clock::now();
    cout << "\nTotal wall time: "
         << chrono::duration<double>(end_all - start_all).count() << " s\n";
    return 0;
}