// speedup_fine.cpp
//
// Fine-grid benchmark "neighbors vs overlaps" for the three methods
// (nobits_indep, nobits_shared, bits), driven by the outputs of fit_boundary.py.
//
// The proximity to the boundary is defined directly on the FINE grid in number
// of fine cells, with separate windows for exact beta and interpolated/
// extrapolated beta.
//
// For each (N, beta):
//   1) Read or interpolate the preliminary boundary.
//   2) Classify every fine cell.
//   3) Identify fine boundary cells (unknown side or 8-neighbor sign change).
//   4) Mark fine cells within a fixed number of fine cells of any boundary cell.
//
// Every method of a given cell runs in the same job, on the same graph,
// patterns, initial states and evolution seeds.
//
// Resume: if speedup_fine.csv already exists, its valid lines are kept and the
// corresponding cells are not recomputed.

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <set>
#include <tuple>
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
#include <atomic>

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
// Seeds

static inline unsigned long seed_graph(int run) {
    return 1000 + run;
}

static inline unsigned long seed_init(int run) {
    return 123 + run;
}

static inline unsigned long seed_evol(int run) {
    return 42 + run;
}

static inline unsigned long seed_init_rep(int run, int rep) {
    return seed_init(run) + 1000003UL * rep;
}

static inline unsigned long seed_evol_rep(int run, int rep) {
    return seed_evol(run) + 7919UL * rep;
}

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
vector<double> repeat_timed(
    int n,
    gsl_rng* ran,
    SeedOf&& seed_of,
    Reset&& reset,
    F&& fn,
    Post&& post
) {
    vector<double> t;
    t.reserve(n);

    for (int i = 0; i < n; ++i) {
        reset(i);
        t.push_back(timed_run(ran, seed_of(i), fn));
        post(i);
    }

    return t;
}

struct Stats {
    double mean = NaN;
    double min = NaN;
    double max = NaN;
    double median = NaN;
};

Stats compute_stats(vector<double> v) {
    sort(v.begin(), v.end());

    const size_t n = v.size();

    Stats s;
    s.min = v.front();
    s.max = v.back();
    s.mean = accumulate(v.begin(), v.end(), 0.0) / n;
    s.median = (n % 2)
        ? v[n / 2]
        : 0.5 * (v[n / 2 - 1] + v[n / 2]);

    return s;
}

void write_stats(ostream& o, const Stats& s) {
    o << s.mean << "," << s.min << "," << s.max << "," << s.median;
}

// ─────────────────────────────────────────────────────────────────────────────
// Minimal CSV reading

static bool close_to(double a, double b) {
    return fabs(a - b) <= 1e-4 * max({1.0, fabs(a), fabs(b)});
}

static string trim(const string& s) {
    size_t i = s.find_first_not_of(" \t\r\n");
    size_t j = s.find_last_not_of(" \t\r\n");

    return (i == string::npos)
        ? string()
        : s.substr(i, j - i + 1);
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
            if (header[k] == name)
                return int(k);

        if (required)
            throw runtime_error("missing column: " + name);

        return -1;
    }

    double get(size_t r, int c) const {
        if (c < 0 || c >= int(rows[r].size()))
            return NaN;

        return to_double(rows[r][c]);
    }
};

static vector<string> split_line(const string& line) {
    vector<string> out;
    string field;
    stringstream ss(line);

    while (getline(ss, field, ','))
        out.push_back(trim(field));

    if (!line.empty() && line.back() == ',')
        out.push_back("");

    return out;
}

Csv read_csv(const string& path) {
    ifstream in(path);

    if (!in)
        throw runtime_error("cannot open " + path);

    Csv t;
    string line;

    if (!getline(in, line))
        throw runtime_error("empty file: " + path);

    t.header = split_line(line);

    while (getline(in, line))
        if (!trim(line).empty())
            t.rows.push_back(split_line(line));

    return t;
}

// ─────────────────────────────────────────────────────────────────────────────
// Resume key: identifies a cell already computed

using JobKey = tuple<int, long long, long long, long long, int>;

static JobKey make_key(
    int N,
    double rho,
    double alpha,
    double beta,
    int n_sweeps
) {
    return JobKey(
        N,
        llround(rho * 1e6),
        llround(alpha * 1e6),
        llround(beta * 1e6),
        n_sweeps
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Boundary
//
// a*rho - b*alpha - c >= 0  <=> overlaps wins

enum class Regime {
    Line,
    AllOverlaps,
    AllNeighbors,
    Unknown
};

struct Boundary {
    Regime regime = Regime::Unknown;
    double a = NaN;
    double b = NaN;
    double c = NaN;
};

// +1: overlaps faster
// -1: neighbors faster
//  0: unknown

static int side_of(
    const Boundary& B,
    double rho,
    double alpha
) {
    switch (B.regime) {
        case Regime::Line:
            return (B.a * rho - B.b * alpha - B.c >= 0) ? +1 : -1;

        case Regime::AllOverlaps:
            return +1;

        case Regime::AllNeighbors:
            return -1;

        default:
            return 0;
    }
}

using BoundaryTable =
    map<int, vector<pair<double, Boundary>>>;

BoundaryTable read_boundaries(const string& path) {
    const Csv t = read_csv(path);

    const int cN = t.col("N");
    const int cB = t.col("beta");

    const int ca = t.col("c1_unit");
    const int cb = t.col("c2_unit");
    const int cc = t.col("c3_unit");

    const int cno = t.col("n_overlaps_wins", false);
    const int cnn = t.col("n_neighbors_wins", false);

    BoundaryTable out;

    for (size_t r = 0; r < t.rows.size(); ++r) {
        Boundary B;

        B.a = t.get(r, ca);
        B.b = t.get(r, cb);
        B.c = t.get(r, cc);

        if (isfinite(B.a) && isfinite(B.b) && isfinite(B.c)) {
            B.regime = Regime::Line;
        }
        else {
            const double no = t.get(r, cno);
            const double nn = t.get(r, cnn);

            if (isfinite(no) && isfinite(nn)) {
                if (no > 0 && nn == 0)
                    B.regime = Regime::AllOverlaps;

                if (nn > 0 && no == 0)
                    B.regime = Regime::AllNeighbors;
            }
        }

        out[int(lround(t.get(r, cN)))].push_back({
            t.get(r, cB), B
        });
    }

    for (auto& kv : out) {
        sort(
            kv.second.begin(),
            kv.second.end(),
            [](const pair<double, Boundary>& x,
               const pair<double, Boundary>& y) {
                return x.first < y.first;
            }
        );
    }

    return out;
}

struct BetaPlan {
    Boundary lo;
    Boundary hi;
    double beta_lo;
    double beta_hi;
    const char* source;
};

BetaPlan plan_for_beta(
    const vector<pair<double, Boundary>>& v,
    double beta
) {
    for (const auto& p : v)
        if (close_to(p.first, beta))
            return {
                p.second, p.second,
                p.first, p.first,
                "exact"
            };

    if (beta < v.front().first)
        return {
            v.front().second, v.front().second,
            v.front().first, v.front().first,
            "nearest"
        };

    if (beta > v.back().first)
        return {
            v.back().second, v.back().second,
            v.back().first, v.back().first,
            "nearest"
        };

    size_t k = 0;

    while (!(v[k].first < beta && beta < v[k + 1].first))
        ++k;

    return {
        v[k].second,
        v[k + 1].second,
        v[k].first,
        v[k + 1].first,
        "mean"
    };
}

static int side_planned(
    const BetaPlan& P,
    double beta,
    double rho,
    double alpha
) {
    if (P.lo.regime == Regime::Line &&
        P.hi.regime == Regime::Line) {

        const double w =
            (P.beta_hi != P.beta_lo)
                ? (beta - P.beta_lo) / (P.beta_hi - P.beta_lo)
                : 0.0;

        Boundary m;
        m.regime = Regime::Line;

        m.a = (1 - w) * P.lo.a + w * P.hi.a;
        m.b = (1 - w) * P.lo.b + w * P.hi.b;
        m.c = (1 - w) * P.lo.c + w * P.hi.c;

        return side_of(m, rho, alpha);
    }

    const int s1 = side_of(P.lo, rho, alpha);
    const int s2 = side_of(P.hi, rho, alpha);

    return (s1 == s2) ? s1 : 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Grids

static vector<double> make_grid(
    double lo,
    double hi,
    double step
) {
    vector<double> v;

    for (int k = 0; lo + k * step <= hi + 1e-9; ++k)
        v.push_back(
            round((lo + k * step) * 1e9) / 1e9
        );

    return v;
}

static vector<double> make_decade_grid(
    double lo,
    double hi
) {
    vector<double> v;

    for (int e = -4; e <= 1; ++e)
        for (int m = 1; m <= 9; ++m) {
            const double x =
                round(m * pow(10.0, e) * 1e9) / 1e9;

            if (x >= lo - 1e-12 && x <= hi + 1e-12)
                v.push_back(x);
        }

    return v;
}

static vector<double> make_mixed_grid(
    double lo,
    double hi
) {
    vector<double> v;

    for (int e = -4; e <= -2; ++e)
        for (int m = 1; m <= 9; ++m) {
            const double x =
                round(m * pow(10.0, e) * 1e9) / 1e9;

            if (x >= lo - 1e-12 && x <= hi + 1e-12)
                v.push_back(x);
        }

    for (double x : make_grid(0.1, hi, 0.05))
        v.push_back(x);

    return v;
}

// ─────────────────────────────────────────────────────────────────────────────
// Methods

enum K {
    K_INDEP = 0,
    K_SHARED = 1,
    K_BITS = 2,
    NK = 3
};

static const char* kind_name[NK] = {
    "nobits_indep",
    "nobits_shared",
    "bits"
};

static const char* kind_prefix[NK] = {
    "classic_indep",
    "classic_shared",
    "bitwise"
};

// ─────────────────────────────────────────────────────────────────────────────

int main() {

    // ── Parameters ────────────────────────────────────────────────────────────

    const bool use_kind[NK] = {
        true, true, true
    };

    const string res_dir =
        "../../../results/Hopfield/speedup/";

    const string out_path =
        res_dir + "speedup_fine.csv";

    // Fine grid

    const int P_min = 1;
    const int k_min = 1;

    vector<int> sizes = {
        16, 20, 24, 28, 32
    };

    vector<double> alpha_vals =
        make_mixed_grid(0.001, 1.0);

    vector<double> rho_vals =
        make_mixed_grid(0.001, 1.0);

    vector<double> temperatures =
        make_decade_grid(0.01, 10);

    // ── Boundary proximity (in number of FINE cells) ──────────────────────────
    //
    // Exact beta:                +/- near_rho_cells_exact, +/- near_alpha_cells_exact
    // Interpolated/extrapolated: +/- near_rho_cells_approx, +/- near_alpha_cells_approx

    const int near_rho_cells_exact = 5;
    const int near_alpha_cells_exact = 4;
    const int near_rho_cells_approx = 6;
    const int near_alpha_cells_approx = 5;

    // A single number of sweeps per N

    const int L_min = sizes.front();
    const int N_min = L_min * L_min;

    const int min_sweeps = 32;
    const double sweep_power = -0.5;

    // Benchmark parameters

    const int base_sweeps = 1 << 9;
    const int n_rep = 7;

    const bool print_maps = true;
    const bool dry_run = false;

    sort(alpha_vals.begin(), alpha_vals.end());
    sort(rho_vals.begin(), rho_vals.end());

    // ── Preliminary results, per method ──────────────────────────────────────

    BoundaryTable boundaries[NK];

    for (int k = 0; k < NK; ++k) {
        if (!use_kind[k])
            continue;

        const string bp =
            res_dir + "boundary_" + kind_name[k] + ".csv";

        try {
            boundaries[k] = read_boundaries(bp);

            cout << "[" << kind_name[k]
                 << "] read " << bp << "\n";
        }
        catch (const exception& e) {
            cerr << "Error [" << kind_name[k]
                 << "]: " << e.what() << "\n";

            return 1;
        }
    }

    // ── Plan ──────────────────────────────────────────────────────────────────

    struct Job {
        int L;
        double alpha;
        double temperature;
        double rho;
        int run;
        int N_sweeps;

        bool do_nb[NK];
        bool do_ov[NK];
        bool near[NK];

        int side[NK];
        const char* source[NK];
    };

    struct Plan {
        double T;

        vector<vector<int>> side[NK];
        vector<vector<char>> near[NK];

        const char* source[NK] = {
            "", "", ""
        };
    };

    vector<Job> jobs;

    int run = 0;

    long n_both[NK] = {0};
    long n_nb_only[NK] = {0};
    long n_ov_only[NK] = {0};

    const int nr = int(rho_vals.size());
    const int na = int(alpha_vals.size());

    // Sizes in descending order

    for (auto it = sizes.rbegin();
         it != sizes.rend(); ++it) {

        const int L = *it;
        const int N = L * L;

        const double scale =
            pow(static_cast<double>(N_min) / N, sweep_power);

        for (int k = 0; k < NK; ++k) {
            if (use_kind[k] && !boundaries[k].count(N)) {

                cerr << "Error [" << kind_name[k]
                     << "]: N=" << N
                     << " missing from the preliminary files\n";

                return 1;
            }
        }

        // ── One plan per temperature ──────────────────────────────────────────

        vector<Plan> plans;
        plans.reserve(temperatures.size());

        for (double T : temperatures) {

            const double beta = 1.0 / T;

            Plan pl;
            pl.T = T;

            for (int k = 0; k < NK; ++k) {

                pl.side[k].assign(
                    nr, vector<int>(na, 0)
                );

                pl.near[k].assign(
                    nr, vector<char>(na, 0)
                );

                if (!use_kind[k])
                    continue;

                const BetaPlan P =
                    plan_for_beta(boundaries[k].at(N), beta);

                pl.source[k] = P.source;

                const bool is_approx =
                    string(P.source) != "exact";

                const bool is_mean =
                    (P.beta_lo != P.beta_hi);

                const int rho_win = is_approx
                    ? near_rho_cells_approx
                    : near_rho_cells_exact;

                const int alpha_win = is_approx
                    ? near_alpha_cells_approx
                    : near_alpha_cells_exact;

                // ── Side of each fine cell ────────────────────────────────────

                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < na; ++j)
                        pl.side[k][i][j] = side_planned(
                            P,
                            beta,
                            rho_vals[i],
                            alpha_vals[j]
                        );

                // ── Boundary cells on the fine grid ───────────────────────────
                //
                // A cell is a boundary cell if:
                //   - its side is unknown;
                //   - or one of its 8 neighbours is on the other side.

                vector<vector<char>> bnd(
                    nr, vector<char>(na, 0)
                );

                for (int i = 0; i < nr; ++i) {
                    for (int j = 0; j < na; ++j) {

                        bool b = (pl.side[k][i][j] == 0);

                        for (int di = -1; di <= 1 && !b; ++di) {
                            for (int dj = -1; dj <= 1 && !b; ++dj) {

                                const int ii = i + di;
                                const int jj = j + dj;

                                if (ii < 0 || ii >= nr ||
                                    jj < 0 || jj >= na)
                                    continue;

                                if (pl.side[k][ii][jj] != pl.side[k][i][j])
                                    b = true;
                            }
                        }

                        bnd[i][j] = b;
                    }
                }

                // ── Near-boundary cells (fixed number of fine cells) ──────────
                //
                // A fine cell (i, j) is near the boundary if there exists a
                // boundary cell (ib, jb) with:
                //   |i - ib| <= rho_win  AND  |j - jb| <= alpha_win

                for (int i = 0; i < nr; ++i) {
                    for (int j = 0; j < na; ++j) {

                        bool near_ = false;

                        const int ib_lo = max(0, i - rho_win);
                        const int ib_hi = min(nr - 1, i + rho_win);
                        const int jb_lo = max(0, j - alpha_win);
                        const int jb_hi = min(na - 1, j + alpha_win);

                        for (int ib = ib_lo; ib <= ib_hi && !near_; ++ib) {
                            for (int jb = jb_lo; jb <= jb_hi && !near_; ++jb) {
                                if (bnd[ib][jb])
                                    near_ = true;
                            }
                        }

                        pl.near[k][i][j] = near_;
                    }
                }

                // ── Print plan ────────────────────────────────────────────────

                if (print_maps) {

                    cout << "\n[" << kind_name[k]
                         << "] N=" << N
                         << " beta=" << beta
                         << " (" << P.source;

                    if (is_mean)
                        cout << " of beta=" << P.beta_lo
                             << " and " << P.beta_hi;
                    else
                        cout << ": beta=" << P.beta_lo;

                    cout << ", window +-"
                         << rho_win << " rho cells, +-"
                         << alpha_win << " alpha cells)"
                         << " B=both, o=overlaps, n=neighbors;"
                         << " rows=alpha (top=max), cols=rho\n";

                    for (int j = na - 1; j >= 0; --j) {

                        cout << "  "
                             << setw(6) << alpha_vals[j]
                             << " ";

                        for (int i = 0; i < nr; ++i) {

                            cout << (
                                pl.near[k][i][j]
                                    ? 'B'
                                    : (
                                        pl.side[k][i][j] > 0
                                            ? 'o'
                                            : 'n'
                                    )
                            );
                        }

                        cout << "\n";
                    }
                }
            }

            plans.push_back(std::move(pl));
        }

        // ── Jobs: alpha -> T -> rho ───────────────────────────────────────────

        for (int j = 0; j < na; ++j) {

            for (const Plan& pl : plans) {

                for (int i = 0; i < nr; ++i) {

                    if (int(round(N * alpha_vals[j])) < P_min)
                        continue;

                    if (int(round(N * rho_vals[i])) < k_min)
                        continue;

                    const int scaled_sw =
                        static_cast<int>(
                            round(base_sweeps * scale)
                        );

                    Job job;

                    job.L = L;
                    job.alpha = alpha_vals[j];
                    job.temperature = pl.T;
                    job.rho = rho_vals[i];

                    job.run = ++run;

                    job.N_sweeps =
                        max(min_sweeps, scaled_sw);

                    for (int k = 0; k < NK; ++k) {

                        job.near[k] = pl.near[k][i][j];
                        job.side[k] = pl.side[k][i][j];
                        job.source[k] = pl.source[k];

                        job.do_nb[k] =
                            use_kind[k] &&
                            (job.near[k] || job.side[k] < 0);

                        job.do_ov[k] =
                            use_kind[k] &&
                            (job.near[k] || job.side[k] > 0);

                        if (!use_kind[k])
                            continue;

                        if (job.do_nb[k] && job.do_ov[k])
                            ++n_both[k];

                        else if (job.do_nb[k])
                            ++n_nb_only[k];

                        else
                            ++n_ov_only[k];
                    }

                    jobs.push_back(job);
                }
            }
        }
    }

    // ── Execution order ───────────────────────────────────────────────────────
    //
    // N descending, alpha descending, rho descending.
    // Seeds are unchanged because run was assigned during construction.

    stable_sort(
        jobs.begin(),
        jobs.end(),
        [](const Job& a, const Job& b) {

            if (a.L != b.L)
                return a.L > b.L;

            if (a.alpha != b.alpha)
                return a.alpha > b.alpha;

            if (a.rho != b.rho)
                return a.rho > b.rho;

            return a.run < b.run;
        }
    );

    const int nb_total = int(jobs.size());

    long meas_tot = 0;
    long meas_max = 0;

    cout << "\n=============== \n"
         << "Plan: " << nb_total << " cells\n";

    for (int k = 0; k < NK; ++k) {

        if (!use_kind[k])
            continue;

        const long m =
            2 * n_both[k] +
            n_nb_only[k] +
            n_ov_only[k];

        meas_tot += m;
        meas_max += 2L * nb_total;

        cout << "  [" << setw(13) << kind_name[k]
             << "] both: " << n_both[k]
             << " | neighbors only: " << n_nb_only[k]
             << " | overlaps only: " << n_ov_only[k]
             << " | measurements: " << m
             << " / " << 2L * nb_total
             << " ("
             << fixed << setprecision(1)
             << 100.0 * m / (2.0 * nb_total)
             << "%)\n"
             << defaultfloat << setprecision(6);
    }

    cout << "  total measurements: "
         << meas_tot << " / " << meas_max
         << " ("
         << fixed << setprecision(1)
         << 100.0 * meas_tot / double(max(1L, meas_max))
         << "%)\n"
         << defaultfloat << setprecision(6)
         << "==============="
         << endl;

    // ── Header ────────────────────────────────────────────────────────────────

    ostringstream hs;

    hs << "N,rho,alpha,P,beta,k_eff,n_sweeps,n_rep";

    for (int k = 0; k < NK; ++k) {
        for (const char* m : {"neighbors", "overlaps"}) {
            for (const char* s : {"mean", "min", "max", "median"}) {
                hs << ",t_" << kind_prefix[k]
                   << "_" << m << "_" << s;
            }
        }
    }

    for (int k = 0; k < NK; ++k) {
        const string p = kind_name[k];

        hs << "," << p << "_beta_source"
           << "," << p << "_near_boundary"
           << "," << p << "_predicted";
    }

    const string header = hs.str();

    const size_t n_fields_expected = split_line(header).size();
    const size_t first_time_col = 8;
    const size_t end_time_col = first_time_col + NK * 2 * 4;

    // ── Resume: read the valid lines of an existing speedup_fine.csv ─────────

    set<JobKey> done_keys;
    vector<string> kept_lines;

    {
        ifstream in(out_path, ios::binary);

        if (in) {
            stringstream buf;
            buf << in.rdbuf();
            const string content = buf.str();

            vector<string> lines;
            size_t pos = 0;

            while (pos < content.size()) {
                const size_t nl = content.find('\n', pos);

                if (nl == string::npos)
                    break;   // last line without '\n' = truncated: dropped

                lines.push_back(content.substr(pos, nl - pos));
                pos = nl + 1;
            }

            // Never overwrite a file with another format
            if (!lines.empty() && trim(lines[0]) != header) {
                cerr << "Error: the header of " << out_path
                     << " differs from the expected one; file left untouched\n";
                return 1;
            }

            int dropped = 0;

            for (size_t i = 1; i < lines.size(); ++i) {
                const string& line = lines[i];
                const vector<string> f = split_line(line);

                if (f.size() != n_fields_expected) {
                    ++dropped;
                    continue;
                }

                try {
                    const int N = stoi(f[0]);
                    const double rho = stod(f[1]);
                    const double alpha = stod(f[2]);
                    const double beta = stod(f[4]);
                    const int n_sweeps = stoi(f[6]);

                    // All timing fields must be numbers (nan included)
                    for (size_t c = first_time_col; c < end_time_col; ++c)
                        (void)stod(f[c]);

                    done_keys.insert(
                        make_key(N, rho, alpha, beta, n_sweeps)
                    );

                    kept_lines.push_back(line);
                }
                catch (...) {
                    ++dropped;
                }
            }

            cout << "Resume: " << kept_lines.size()
                 << " valid lines read from " << out_path
                 << " (" << dropped << " invalid line(s) ignored)\n";
        }
        else {
            cout << "No " << out_path << " found: starting from scratch\n";
        }
    }

    // Remove the jobs already done (job.run, hence the seeds, is unchanged)

    jobs.erase(
        remove_if(
            jobs.begin(),
            jobs.end(),
            [&](const Job& j) {
                return done_keys.count(
                    make_key(
                        j.L * j.L,
                        j.rho,
                        j.alpha,
                        1.0 / j.temperature,
                        j.N_sweeps
                    )
                ) > 0;
            }
        ),
        jobs.end()
    );

    const int nb_runs = int(jobs.size());

    cout << "Jobs to run: " << nb_runs
         << " / " << nb_total << endl;

    if (dry_run)
        return 0;

    if (nb_runs == 0) {
        cout << "Nothing to do.\n";
        return 0;
    }

    // ── Output ────────────────────────────────────────────────────────────────
    //
    // The kept lines are first written to a temporary file, which then replaces
    // the old one: no data is lost if the program is stopped during this step.

    const string tmp_path = out_path + ".tmp";

    {
        ofstream tmp(tmp_path);

        tmp << header << "\n";

        for (const string& l : kept_lines)
            tmp << l << "\n";

        tmp.close();

        if (!tmp) {
            cerr << "cannot write " << tmp_path << "\n";
            return 1;
        }
    }

    if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        cerr << "cannot replace " << out_path << "\n";
        return 1;
    }

    ofstream out(out_path, ios::app);

    if (!out) {
        cerr << "cannot write " << out_path << "\n";
        return 1;
    }

    out << setprecision(10);

    auto start_all = chrono::steady_clock::now();

    atomic<int> done_runs{0};

    #pragma omp parallel for schedule(dynamic)
    for (int job_id = 0; job_id < nb_runs; ++job_id) {

        const Job& job = jobs[job_id];

        const int N = job.L * job.L;

        const double beta = 1.0 / job.temperature;

        const int P =
            static_cast<int>(round(N * job.alpha));

        const double rho = job.rho;

        const bool save = false;
        const int freq = 1;
        const int burn_in = 0;

        gsl_rng* ran = gsl_rng_alloc(gsl_rng_gfsr4);

        // ── Models ────────────────────────────────────────────────────────────

        HopfieldBits bits_nb(
            N, beta, job.N_sweeps, P
        );

        unique_ptr<HopfieldBits> bits_ov;

        unique_ptr<HopfieldNoBits> classic;

        const bool need_classic =
            job.do_nb[K_INDEP] ||
            job.do_ov[K_INDEP] ||
            job.do_nb[K_SHARED] ||
            job.do_ov[K_SHARED];

        using CfgT =
            decay_t<decltype(bits_nb.getSpinsConfig())>;

        using CfgBitsT =
            decay_t<decltype(bits_nb.getSpinsConfigBits())>;

        gsl_rng_set(ran, seed_graph(job.run));

        bits_nb.initNetwork_RegularRandom(rho, ran);

        if (job.do_ov[K_BITS]) {

            bits_ov.reset(
                new HopfieldBits(N, beta, job.N_sweeps, P)
            );

            copy_graph(bits_nb, *bits_ov);
        }

        if (need_classic) {

            classic.reset(
                new HopfieldNoBits(N, beta, job.N_sweeps, P)
            );

            copy_graph(bits_nb, *classic);
        }

        const int k_eff = bits_nb.getDegrees()[0];

        // ── Patterns and initial states ───────────────────────────────────────

        gsl_rng_set(ran, seed_init_rep(job.run, 0));

        bits_nb.initSpinsBits(ran);
        bits_nb.toCanonical();
        bits_nb.initPatternsBits(ran);

        auto patterns =
            bits_nb.getPatternsBitsToCanonical();

        auto patterns_bits =
            bits_nb.getPatternsBits();

        if (bits_ov)
            bits_ov->initPatternsFromConfigBits(patterns_bits);

        if (classic)
            classic->initPatternsFromConfig(patterns);

        vector<CfgT> init_cfg(n_rep);
        vector<CfgBitsT> init_bits(n_rep);

        init_cfg[0] = bits_nb.getSpinsConfig();
        init_bits[0] = bits_nb.getSpinsConfigBits();

        for (int i = 1; i < n_rep; ++i) {

            gsl_rng_set(ran, seed_init_rep(job.run, i));

            bits_nb.initSpinsBits(ran);
            bits_nb.toCanonical();

            init_cfg[i] = bits_nb.getSpinsConfig();
            init_bits[i] = bits_nb.getSpinsConfigBits();
        }

        auto seed_of = [&](int i) {
            return seed_evol_rep(job.run, i);
        };

        // ── Snapshots ─────────────────────────────────────────────────────────

        vector<CfgT> start[NK][2];
        vector<CfgT> end_[NK][2];

        for (int k = 0; k < NK; ++k) {
            for (int o = 0; o < 2; ++o) {
                start[k][o].resize(n_rep);
                end_[k][o].resize(n_rep);
            }
        }

        // ── Measurement ───────────────────────────────────────────────────────

        auto measure = [&](int k, bool ov) -> Stats {

            vector<CfgT>& st = start[k][ov];
            vector<CfgT>& en = end_[k][ov];

            if (k == K_BITS) {

                HopfieldBits& m =
                    ov ? *bits_ov : bits_nb;

                return compute_stats(
                    repeat_timed(
                        n_rep,
                        ran,
                        seed_of,

                        [&](int i) {
                            m.initSpinsFromConfigBits(init_bits[i]);
                            m.toCanonical();
                            st[i] = m.getSpinsConfig();
                        },

                        [&] {
                            if (ov)
                                m.runSweeps_overlaps(
                                    ran, save, freq, burn_in
                                );
                            else
                                m.runSweeps_neighbors(
                                    ran, save, freq, burn_in
                                );
                        },

                        [&](int i) {
                            m.toCanonical();
                            en[i] = m.getSpinsConfig();
                        }
                    )
                );
            }

            return compute_stats(
                repeat_timed(
                    n_rep,
                    ran,
                    seed_of,

                    [&](int i) {
                        classic->initSpinsFromConfig(init_cfg[i]);
                        st[i] = classic->getSpinsConfig();
                    },

                    [&] {

                        if (k == K_INDEP) {

                            if (ov)
                                classic->runSweepsIndependentRNG_overlaps(
                                    ran, save, freq
                                );
                            else
                                classic->runSweepsIndependentRNG_neighbors(
                                    ran, save, freq
                                );
                        }
                        else {

                            if (ov)
                                classic->runSweepsSharedRNG_overlaps(
                                    ran, save, freq
                                );
                            else
                                classic->runSweepsSharedRNG_neighbors(
                                    ran, save, freq
                                );
                        }
                    },

                    [&](int i) {
                        en[i] = classic->getSpinsConfig();
                    }
                )
            );
        };

        // ── Measurements, in series ───────────────────────────────────────────

        Stats s[NK][2];

        for (int k = 0; k < NK; ++k) {

            if (job.do_nb[k])
                s[k][0] = measure(k, false);

            if (job.do_ov[k])
                s[k][1] = measure(k, true);
        }

        // ── Consistency checks ────────────────────────────────────────────────

        auto check = [&](
            const char* stage,
            int ka,
            int oa,
            int kb,
            int ob,
            int i,
            const CfgT& a,
            const CfgT& b
        ) {

            if (!IO.check_equality_configs(a, b, N)) {

                #pragma omp critical(print_check)

                cout << "[FAILED] run " << job.run
                     << " rep " << i
                     << " | " << stage
                     << " | "
                     << kind_name[ka]
                     << (oa ? "(ov)" : "(nb)")
                     << " vs "
                     << kind_name[kb]
                     << (ob ? "(ov)" : "(nb)")
                     << "\n";
            }
        };

        auto ran_ = [&](int k, int o) {
            return o ? job.do_ov[k] : job.do_nb[k];
        };

        for (int i = 0; i < n_rep; ++i) {

            // Before evolution

            for (int k = 0; k < NK; ++k) {
                for (int o = 0; o < 2; ++o) {

                    if (ran_(k, o)) {
                        check(
                            "before",
                            k, o,
                            k, o,
                            i,
                            start[k][o][i],
                            init_cfg[i]
                        );
                    }
                }
            }

            // After evolution: shared RNG and bits

            const int grp[4][2] = {
                {K_SHARED, 0},
                {K_SHARED, 1},
                {K_BITS, 0},
                {K_BITS, 1}
            };

            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {

                    if (ran_(grp[a][0], grp[a][1]) &&
                        ran_(grp[b][0], grp[b][1])) {

                        check(
                            "after shared RNG",
                            grp[a][0], grp[a][1],
                            grp[b][0], grp[b][1],
                            i,
                            end_[grp[a][0]][grp[a][1]][i],
                            end_[grp[b][0]][grp[b][1]][i]
                        );
                    }
                }
            }

            // Independent RNG: neighbors vs overlaps

            if (ran_(K_INDEP, 0) &&
                ran_(K_INDEP, 1)) {

                check(
                    "after indep RNG",
                    K_INDEP, 0,
                    K_INDEP, 1,
                    i,
                    end_[K_INDEP][0][i],
                    end_[K_INDEP][1][i]
                );
            }
        }

        // ── Predicted winner ──────────────────────────────────────────────────

        const char* predicted[NK];

        for (int k = 0; k < NK; ++k) {

            predicted[k] =
                !use_kind[k]
                    ? ""
                    : job.side[k] > 0
                        ? "overlaps"
                        : job.side[k] < 0
                            ? "neighbors"
                            : "unknown";
        }

        // ── Write CSV ─────────────────────────────────────────────────────────

        #pragma omp critical(write_csv)
        {
            out << N << ","
                << rho << ","
                << job.alpha << ","
                << P << ","
                << beta << ","
                << k_eff << ","
                << job.N_sweeps << ","
                << n_rep;

            for (int k = 0; k < NK; ++k) {
                for (int o = 0; o < 2; ++o) {
                    out << ",";
                    write_stats(out, s[k][o]);
                }
            }

            for (int k = 0; k < NK; ++k) {
                out << ","
                    << job.source[k]
                    << ","
                    << int(job.near[k])
                    << ","
                    << predicted[k];
            }

            out << "\n";
            out.flush();

            const int done = done_runs.fetch_add(1) + 1;
            const double elapsed = chrono::duration<double>(
                chrono::steady_clock::now() - start_all
            ).count();
            const double eta = (elapsed / done) * (nb_runs - done);

            // Displayed counter: starts at 0, in order of completion
            cout << "Run " << done - 1
                 << "/" << nb_runs
                 << " (id=" << job.run
                 << ", N=" << N
                 << ", rho=" << rho
                 << ", alpha=" << job.alpha
                 << ", beta=" << beta
                 << ", k=" << k_eff
                 << ", N_sweeps=" << job.N_sweeps
                 << ") median:";

            for (int k = 0; k < NK; ++k) {
                if (!use_kind[k])
                    continue;

                cout << " "
                     << kind_name[k]
                     << (job.near[k] ? "*" : "")
                     << "[nb=" << s[k][0].median
                     << "s, ov=" << s[k][1].median
                     << "s]";
            }

            cout << " | ETA=" << fixed << setprecision(1) << eta << "s"
                 << defaultfloat << setprecision(6)
                 << " | thread=" << omp_get_thread_num() << endl;
        }

        gsl_rng_free(ran);
    }

    // ── End ───────────────────────────────────────────────────────────────────

    auto end_all = chrono::steady_clock::now();

    cout << "\nTotal wall time: "
         << chrono::duration<double>(
                end_all - start_all
            ).count()
         << " s\n";

    return 0;
}