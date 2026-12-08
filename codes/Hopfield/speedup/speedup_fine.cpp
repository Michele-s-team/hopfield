// speedup_fine.cpp
//
// Fine-grid benchmark "neighbors vs overlaps", driven by the outputs of
// fit_boundary.py on the preliminary run:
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
//
// A single N_sweeps is used: t0 is known from the preliminary run, so
//   t1 = (t_median - t0) / N_sweeps.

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
static int side_planned(const BetaPlan& P, double rho, double alpha) {
    if (P.lo.regime == Regime::Line && P.hi.regime == Regime::Line) {
        Boundary m;
        m.regime = Regime::Line;
        m.a = 0.5 * (P.lo.a + P.hi.a);
        m.b = 0.5 * (P.lo.b + P.hi.b);
        m.c = 0.5 * (P.lo.c + P.hi.c);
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

enum class Kind { Bits, ClassicIndep, ClassicShared };

int main() {
    // ── Parameters ────────────────────────────────────────────────────────────
    // Method compared (same name as the --kinds of fit_boundary.py):
    //   "bits" | "nobits_indep" | "nobits_shared"
    const string kind_name = "bits";

    const string res_dir       = "../../../results/Hopfield/speedup/";
    const string init_path     = res_dir + "init_times_" + kind_name + ".csv";
    const string boundary_path = res_dir + "boundary_"   + kind_name + ".csv";
    const string out_path      = res_dir + "speedup_fine_" + kind_name + ".csv";

    // Fine grid
    vector<int>    sizes        = {16};
    vector<double> alpha_vals   = make_grid(0.05,  0.8, 0.025);
    vector<double> rho_vals     = make_grid(0.05,  1.0, 0.025);
    vector<double> temperatures = make_grid(0.05,  1.0, 0.05);

    // "Near the boundary": half-width of the window, in number of fine cells
    //   *_exact : beta present in the preliminary run (or nearest, out of range)
    //   *_mean  : beta absent, boundary = mean of the two surrounding betas
    const int near_rho_exact   = 2;
    const int near_alpha_exact = 2;
    const int near_rho_mean    = 3;
    const int near_alpha_mean  = 3;

    // A single number of sweeps (t0 known from the preliminary run)
    const int N_sweeps = 1 << 11;
    const int n_rep    = 5;

    // Single-regime betas: thresholds on the extrapolated overlaps fraction
    const bool   infer_single = true;
    const double infer_f_lo   = 0.25;   // <= : neighbors everywhere
    const double infer_f_hi   = 0.75;   // >= : overlaps everywhere

    const bool print_maps = true;    // map of the plan per (N, beta)
    const bool dry_run    = false;   // true: print the plan only, run nothing

    // ── Method ────────────────────────────────────────────────────────────────
    Kind kind;
    string prefix;
    if      (kind_name == "bits")          { kind = Kind::Bits;          prefix = "t_bitwise"; }
    else if (kind_name == "nobits_indep")  { kind = Kind::ClassicIndep;  prefix = "t_classic_indep"; }
    else if (kind_name == "nobits_shared") { kind = Kind::ClassicShared; prefix = "t_classic_shared"; }
    else { cerr << "unknown kind: " << kind_name << "\n"; return 1; }

    sort(alpha_vals.begin(), alpha_vals.end());
    sort(rho_vals.begin(), rho_vals.end());

    // ── Preliminary results ───────────────────────────────────────────────────
    BoundaryTable      boundaries;
    map<int, InitGrid> init;
    try {
        boundaries = read_boundaries(boundary_path);
        init       = read_init(init_path);
        if (infer_single) infer_single_regimes(boundaries, init, infer_f_lo, infer_f_hi);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    cout << "read " << boundary_path << " and " << init_path << "\n";

    // ── Plan ──────────────────────────────────────────────────────────────────
    struct Job {
        int L; double alpha, temperature, rho; int run;
        bool do_nb, do_ov, near; int side; const char* beta_source;
        double t0_nb, t0_ov;
    };
    vector<Job> jobs;
    int run = 0;
    long n_both = 0, n_nb_only = 0, n_ov_only = 0;
    const int nr = int(rho_vals.size()), na = int(alpha_vals.size());

    for (int L : sizes) {
        const int N = L * L;
        if (!boundaries.count(N) || !init.count(N)) {
            cerr << "Error: N=" << N << " missing from the preliminary files\n";
            return 1;
        }
        const InitGrid& ig = init.at(N);

        for (double T : temperatures) {
            const double beta = 1.0 / T;
            const BetaPlan P = plan_for_beta(boundaries.at(N), beta);
            const bool is_mean    = (P.beta_lo != P.beta_hi);
            const int  near_rho   = is_mean ? near_rho_mean   : near_rho_exact;
            const int  near_alpha = is_mean ? near_alpha_mean : near_alpha_exact;

            // side of each fine cell
            vector<vector<int>> side(nr, vector<int>(na));
            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < na; ++j)
                    side[i][j] = side_planned(P, rho_vals[i], alpha_vals[j]);

            // near the boundary: unknown side, or other side within the window
            vector<vector<char>> near(nr, vector<char>(na, 0));
            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < na; ++j) {
                    bool nr_ = (side[i][j] == 0);
                    for (int di = -near_rho; di <= near_rho && !nr_; ++di)
                        for (int dj = -near_alpha; dj <= near_alpha && !nr_; ++dj) {
                            const int ii = i + di, jj = j + dj;
                            if (ii >= 0 && ii < nr && jj >= 0 && jj < na && side[ii][jj] != side[i][j])
                                nr_ = true;
                        }
                    near[i][j] = nr_;
                }

            if (print_maps) {
                cout << "\nN=" << N << " beta=" << beta << " (" << P.source;
                if (P.beta_lo != P.beta_hi) cout << " of beta=" << P.beta_lo << " and " << P.beta_hi;
                else                        cout << ": beta=" << P.beta_lo;
                cout << ", window +-" << near_rho << " rho, +-" << near_alpha << " alpha)  B=both, o=overlaps, n=neighbors; rows=alpha (top=max), cols=rho\n";
                for (int j = na - 1; j >= 0; --j) {
                    cout << "  " << setw(6) << alpha_vals[j] << " ";
                    for (int i = 0; i < nr; ++i)
                        cout << (near[i][j] ? 'B' : (side[i][j] > 0 ? 'o' : 'n'));
                    cout << "\n";
                }
            }

            for (int i = 0; i < nr; ++i)
                for (int j = 0; j < na; ++j) {
                    Job job;
                    job.L = L; job.alpha = alpha_vals[j]; job.temperature = T; job.rho = rho_vals[i];
                    job.run = ++run;
                    job.near  = near[i][j];
                    job.side  = side[i][j];
                    job.do_nb = job.near || side[i][j] < 0;
                    job.do_ov = job.near || side[i][j] > 0;
                    job.beta_source = P.source;
                    job.t0_nb = interp_t0(ig, ig.t0_nb, job.rho, job.alpha);
                    job.t0_ov = interp_t0(ig, ig.t0_ov, job.rho, job.alpha);
                    if (job.do_nb && job.do_ov) ++n_both;
                    else if (job.do_nb)         ++n_nb_only;
                    else                        ++n_ov_only;
                    jobs.push_back(job);
                }
        }
    }

    const int nb_runs = int(jobs.size());
    cout << "\nPlan: " << nb_runs << " cells | both: " << n_both
         << " | neighbors only: " << n_nb_only << " | overlaps only: " << n_ov_only
         << " | measurements: " << (2 * n_both + n_nb_only + n_ov_only)
         << " / " << 2 * nb_runs << " (" << fixed << setprecision(1)
         << 100.0 * (2 * n_both + n_nb_only + n_ov_only) / (2.0 * nb_runs) << "%)\n"
         << defaultfloat << setprecision(6);
    if (dry_run) return 0;

    // ── Output ────────────────────────────────────────────────────────────────
    ofstream out(out_path);
    if (!out) { cerr << "cannot write " << out_path << "\n"; return 1; }
    out << "N,rho,alpha,P,beta,k_eff,n_sweeps,n_rep,beta_source,near_boundary,predicted,"
           "run_neighbors,run_overlaps";
    for (const char* m : {"neighbors", "overlaps"})
        for (const char* s : {"mean", "min", "max", "median"})
            out << "," << prefix << "_" << m << "_" << s;
    out << ",t0_neighbors,t0_overlaps,t1_neighbors,t1_overlaps,winner\n";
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

        const bool save    = false;
        const int  freq    = 1;
        const int  burn_in = 0;

        gsl_rng* ran = gsl_rng_alloc(gsl_rng_gfsr4);

        // bits_nb always exists: it builds the graph, the patterns and the initial states
        HopfieldBits bits_nb(N, beta, N_sweeps, P);
        unique_ptr<HopfieldBits>   bits_ov;
        unique_ptr<HopfieldNoBits> classic;

        using CfgT     = decay_t<decltype(bits_nb.getSpinsConfig())>;
        using CfgBitsT = decay_t<decltype(bits_nb.getSpinsConfigBits())>;

        gsl_rng_set(ran, seed_graph(job.run));
        bits_nb.initNetwork_RegularRandom(rho, ran);
        if (kind == Kind::Bits) {
            if (job.do_ov) {
                bits_ov.reset(new HopfieldBits(N, beta, N_sweeps, P));
                copy_graph(bits_nb, *bits_ov);
            }
        } else {
            classic.reset(new HopfieldNoBits(N, beta, N_sweeps, P));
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

        vector<CfgT> end_nb(n_rep), end_ov(n_rep);
        auto seed_of = [&](int i) { return seed_evol_rep(job.run, i); };

        auto reset_bits = [&](HopfieldBits& m, int i) {
            m.initSpinsFromConfigBits(init_bits[i]);
            m.toCanonical();
        };
        auto post_bits = [&](HopfieldBits& m, vector<CfgT>& e, int i) {
            m.toCanonical();
            e[i] = m.getSpinsConfig();
        };

        Stats s_nb, s_ov;   // NaN if not measured

        if (job.do_nb) {
            if (kind == Kind::Bits)
                s_nb = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { reset_bits(bits_nb, i); },
                    [&] { bits_nb.runSweeps_neighbors(ran, save, freq, burn_in); },
                    [&](int i) { post_bits(bits_nb, end_nb, i); }));
            else if (kind == Kind::ClassicIndep)
                s_nb = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { classic->initSpinsFromConfig(init_cfg[i]); },
                    [&] { classic->runSweepsIndependentRNG_neighbors(ran, save, freq); },
                    [&](int i) { end_nb[i] = classic->getSpinsConfig(); }));
            else
                s_nb = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { classic->initSpinsFromConfig(init_cfg[i]); },
                    [&] { classic->runSweepsSharedRNG_neighbors(ran, save, freq); },
                    [&](int i) { end_nb[i] = classic->getSpinsConfig(); }));
        }

        if (job.do_ov) {
            if (kind == Kind::Bits)
                s_ov = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { reset_bits(*bits_ov, i); },
                    [&] { bits_ov->runSweeps_overlaps(ran, save, freq, burn_in); },
                    [&](int i) { post_bits(*bits_ov, end_ov, i); }));
            else if (kind == Kind::ClassicIndep)
                s_ov = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { classic->initSpinsFromConfig(init_cfg[i]); },
                    [&] { classic->runSweepsIndependentRNG_overlaps(ran, save, freq); },
                    [&](int i) { end_ov[i] = classic->getSpinsConfig(); }));
            else
                s_ov = compute_stats(repeat_timed(n_rep, ran, seed_of,
                    [&](int i) { classic->initSpinsFromConfig(init_cfg[i]); },
                    [&] { classic->runSweepsSharedRNG_overlaps(ran, save, freq); },
                    [&](int i) { end_ov[i] = classic->getSpinsConfig(); }));
        }

        // Consistency: with a shared RNG (bits, nobits_shared), nb and ov must end identically
        if (job.do_nb && job.do_ov && kind != Kind::ClassicIndep)
            for (int i = 0; i < n_rep; ++i)
                if (!IO.check_equality_configs(end_nb[i], end_ov[i], N)) {
                    #pragma omp critical(print_check)
                    cout << "[FAILED] run " << job.run << " rep " << i << " | neighbors vs overlaps after evolution\n";
                }

        // t1 = (t - t0) / S
        const double t1_nb = (s_nb.median - job.t0_nb) / N_sweeps;
        const double t1_ov = (s_ov.median - job.t0_ov) / N_sweeps;
        const char* predicted = job.side > 0 ? "overlaps" : (job.side < 0 ? "neighbors" : "unknown");
        const char* winner;
        if (job.do_nb && job.do_ov) {
            if (isfinite(t1_nb) && isfinite(t1_ov)) winner = (t1_nb >= t1_ov) ? "overlaps" : "neighbors";
            else                                    winner = (s_nb.median >= s_ov.median) ? "overlaps" : "neighbors";
        } else {
            winner = job.do_ov ? "overlaps" : "neighbors";
        }

        #pragma omp critical(write_csv)
        {
            out << N << "," << rho << "," << job.alpha << "," << P << "," << beta << ","
                << k_eff << "," << N_sweeps << "," << n_rep << ","
                << job.beta_source << "," << int(job.near) << "," << predicted << ","
                << int(job.do_nb) << "," << int(job.do_ov) << ",";
            write_stats(out, s_nb); out << ",";
            write_stats(out, s_ov); out << ",";
            out << job.t0_nb << "," << job.t0_ov << "," << t1_nb << "," << t1_ov << "," << winner << "\n";
            out.flush();

            cout << "Run " << job.run << "/" << nb_runs
                 << " (N=" << N << ", rho=" << rho << ", alpha=" << job.alpha << ", beta=" << beta
                 << ", k=" << k_eff << ")"
                 << (job.near ? " [near]" : "")
                 << " median nb=" << s_nb.median << "s ov=" << s_ov.median << "s -> " << winner
                 << " | thread=" << omp_get_thread_num() << "\n";
        }

        gsl_rng_free(ran);
    }

    auto end_all = chrono::steady_clock::now();
    cout << "\nTotal wall time: "
         << chrono::duration<double>(end_all - start_all).count() << " s\n";
    return 0;
}