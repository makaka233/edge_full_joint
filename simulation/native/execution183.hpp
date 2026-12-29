#pragma once
#include "scenario.hpp"
#include <algorithm>
#include <cstdint>
#include <random>

// Synthetic inference kernels. IDs are categorical. Only the simulator needs
// the fixed, randomly permuted cross-flow performance table.
struct Execution183 {
    int kernel[model::STAGE_COUNT], hardware[32];
    double factor[model::STAGE_COUNT][32];

    static int draw(std::mt19937_64& rng, std::uint64_t n) {
        std::uint64_t x;
        do { x=rng(); } while (x<(std::uint64_t(0)-n)%n);
        return int(x%n);
    }
    template<class T, std::size_t N>
    static void shuffle(T (&a)[N], std::mt19937_64& rng) {
        for (int i=int(N);i>1;--i) std::swap(a[i-1],a[draw(rng,i)]);
    }
    Execution183() { reset(0,false); }

    void reset(std::uint64_t seed, bool enabled) {
        std::mt19937_64 table(0x73f06c92eb82511aULL);
        double work[32][8];
        for (auto& row:work) {
            for (int h=0;h<8;++h) row[h]=h<2 ? .0625 : h<4 ? .375 : 1.;
            shuffle(row,table);
        }
        std::mt19937_64 hardware_rng(seed^0x0c4add891034a5c7ULL);
        std::mt19937_64 kernel_rng(seed^0x95fda18bb2009306ULL);
        for (int n=0;n<32;++n) hardware[n]=n/4;
        shuffle(hardware,hardware_rng);
        for (int i=0;i<model::STAGE_COUNT;++i) {
            kernel[i]=draw(kernel_rng,32);
            for (int n=0;n<32;++n)
                factor[i][n]=enabled ? work[kernel[i]][hardware[n]] : 1.;
        }
    }
};
