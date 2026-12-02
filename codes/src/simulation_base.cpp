//
//  simulation_base.cpp
//  hopfield
//
//  Created by Bastien on 02/06/2026.
//
//
#include "simulation_base.hpp"
#include "main.hpp"

#include <sstream>
#include <iomanip>


// =====================================================
// CONSTRUCTION
// =====================================================

SimulationBase::SimulationBase(int N,
                                double beta,
                                int N_sweeps)
    : SpinSystem(N),
      m_metropolis(beta, N_sweeps)
{}

void SimulationBase::SetBaseFolder(const string& folder){
    m_base_folder = folder;
}

// =====================================================
// UTILITIES
// =====================================================

int SimulationBase::num_blocks(int N){
    return (N + BLOCK_MASK) / BITS_PER_BLOCK;
}

uint64_t SimulationBase::PackBlock(const int* data, int start, int end){
    uint64_t packed = 0;
    for (int i = start; i < end; ++i){
        packed <<= 1;
        if (data[i] > 0)
            packed |= 1ULL;
    }
    return packed;
}

// =====================================================
// FILE MANAGEMENT — MAGNETIZATIONS
// =====================================================

void SimulationBase::OpenMagnetizationFiles(){
    m_io.OpenMagnetizationFiles(m_base_folder, N, m_metropolis.getBeta());
}

void SimulationBase::CloseMagnetizationFiles(){
    m_io.CloseMagnetizationFiles();
}

string SimulationBase::format_beta(double beta){
    ostringstream oss;
    oss << fixed << setprecision(6) << beta;
    return oss.str();
}

// =====================================================
// FILE MANAGEMENT — SPIN CONFIGURATIONS
// =====================================================

void SimulationBase::OpenSpinFiles(){
    m_io.OpenSpinFiles(m_base_folder, N, m_metropolis.getBeta());
}
void SimulationBase::CloseSpinFiles(){
    m_io.CloseSpinFiles();
}

// =====================================================
// GET OBSERVABLES
// =====================================================

void SimulationBase::GetMagnetizations(vector<double>& magnetizations){
    magnetizations.resize(n_bits);
    for (int r = 0; r < n_bits; ++r){
        double sum = 0.0;
        for (int i = 0; i < N; ++i){
            sum += spins_set[i * n_bits + r];
        }
        magnetizations[r] = sum / N;
    }
}

// Converts the +-1 spins into packed binary blocks, for each iteration
void SimulationBase::PackSpinConfigurations(vector<vector<uint64_t>>& configs){
    const int n_blocks = num_blocks(N);
    configs.assign(n_bits, vector<uint64_t>(n_blocks));

    vector<int> binary(N);
    for (int r = 0; r < n_bits; ++r){
        for (int i = 0; i < N; ++i)
            binary[i] = (spins_set[i * n_bits + r]; > 0) ? 1 : 0;

        for (int b = 0; b < n_blocks; ++b){
            int start = b * BITS_PER_BLOCK;
            int end   = min(N, start + BITS_PER_BLOCK);
            configs[r][b] = PackBlock(binary.data(), start, end);
        }
    }
}


// =====================================================
// OBSERVABLE SAVING
// =====================================================

void SimulationBase::SaveMagnetizations(int sweep){
    vector<double> mags(n_bits);
    GetMagnetizations(mags);
    m_io.SaveMagnetizations(sweep, mags);
}

void SimulationBase::SaveSpinConfigurations(int sweep){
    vector<vector<uint64_t>> configs;
    PackSpinConfigurations(configs);
    m_io.SaveSpinConfigurations(sweep, configs);
}

void SimulationBase::SavePatterns(const vector<int>& patterns, int P){
    m_io.SavePatterns(m_base_folder, patterns, N, P);
}

void SimulationBase::saveAndReport(int done, bool save, int save_stride,
                                 int total_sweeps, int progress_stride, int burn_in, bool talk) {
    if (save && done > burn_in && (done % save_stride == 0))
        SaveSpinConfigurations(done);

    if (done % progress_stride == 0 && talk)
        cout << "\rSweep: " << done
             << " (" << done * 100 / total_sweeps << "%)    "
             << flush;
}

// =====================================================
// METROPOLIS
// =====================================================
int SimulationBase::randomNumber(gsl_rng* ran, int max, int factor){
    return m_metropolis.randomNumber(ran, max, factor);
}

int SimulationBase::getNSweeps() const {
    return m_metropolis.getNSweeps();
}

void SimulationBase::setNSweeps(int n){
    m_metropolis.setNSweeps(n);
}

double SimulationBase::getBeta() const {
    return m_metropolis.getBeta();
}

void SimulationBase::setBeta(double new_beta){
    m_metropolis.setBeta(new_beta);
}