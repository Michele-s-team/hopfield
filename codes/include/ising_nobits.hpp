//
//  ising_nobits.hpp
//  hopfield
//
//  Created by Bastien on 20/04/2026.
//
// THIS CLASS IMPLEMENTS THE CLASSIC SIMULATION OF THE ISING HAMILTONIAN ON THE GENERATED NETWORK

#ifndef isingnobits_hpp
#define isingnobits_hpp

#include <iostream>
#include <sstream>
#include <fstream>
#include <vector>

#include "ising_model.hpp"

using namespace std;

class IsingNoBits : public IsingModel {

public:
    using IsingModel::IsingModel;

    void runSweepsSharedRNG(gsl_rng* ran, bool save, double freq, int burn_in=0, bool talk=false);
    void runSweepsIndependentRNG(gsl_rng* ran, bool save, double freq, int burn_in=0, bool talk=false);

private:

    int DeltaE(int spin, int realization); // local energy variation for spin flip decision
    void DeltaE_all(int spin, vector<int>& delta_E);
 
};


#endif
