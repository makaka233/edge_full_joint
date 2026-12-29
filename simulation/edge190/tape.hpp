#pragma once

#include "../edge185/workload.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <random>
#include <stdexcept>
#include <vector>

namespace edge190 {
using Arrival = edge184::Arrival;

struct Frame {
    std::vector<double> core;
    double work[22], input[22], alpha[8], beta[8];
};

struct Layout {
    int n=0, edges=0;
    std::vector<int> workers, hardware;
    int kernel[22], ingress[32];
    std::vector<double> ram, ssd, rate;
    std::vector<std::vector<double>> factor;
    std::vector<std::array<int,2>> edge;
    std::vector<std::vector<std::vector<int>>> path;
    std::vector<std::array<double,2>> xy;
};
} // namespace edge190

#include "network.hpp"

namespace edge190 {
class Tape {
    const std::uint64_t seed_;
    edge185::Workload source_;
    std::mutex frame_mutex_;
    std::vector<Frame> frames_;
    std::vector<double> phase_;
    std::array<double,4> regional_{};
    std::mt19937_64 supply_rng_;

    // A homogeneous point process on the unit square, conditioned here
    // only on non-emptiness. network() samples the locations given N.
    int population() const {
        std::mt19937_64 rng(seed_ ^ 0x49135d2cd41c93eaULL);
        std::poisson_distribution<int> count(32.);
        int n;
        do { n=count(rng); } while (n==0);
        return n;
    }

    void provision(const double* table) {
        const int sites=layout.n;
        std::mt19937_64 cores(seed_ ^ 0xfd92133e41881b3dULL);
        std::mt19937_64 runtime(seed_ ^ 0x0c4add891034a5c7ULL);
        std::mt19937_64 memory(seed_ ^ 0x7a36d0e2b7c40153ULL);
        std::mt19937_64 storage(seed_ ^ 0x48b2175f36bd7ac2ULL);
        std::mt19937_64 phases(seed_ ^ 0xf80549db05c24327ULL);
        for (double& p : regional_) p=change181::detail::fraction(phases());
        layout.ram.resize(sites);
        layout.ssd.resize(sites);
        layout.workers.resize(sites);
        layout.hardware.resize(sites);
        phase_.resize(sites);
        // Draw the original nominal inventory marginals independently,
        // with the original perturbations and no minimum per-host quota.
        // Catalog feasibility is checked externally on the full draw.
        for (int n=0; n<sites; ++n) {
            const int r=Execution183::draw(memory,32);
            const int d=Execution183::draw(storage,32);
            const int nominal_ram=r<19 ? 24 : r<25 ? 26 : r<28 ? 32 : r<29 ? 36 : 40;
            const int nominal_ssd=d<9 ? 256 : d<16 ? 384 : d<24 ? 424 : 640;
            layout.ram[n]=nominal_ram+2*(Execution183::draw(memory,5)-2);
            layout.ssd[n]=nominal_ssd+16*(Execution183::draw(storage,7)-3);
            layout.workers[n]=Execution183::draw(cores,8)<3 ? 8 : 12;
            layout.hardware[n]=Execution183::draw(runtime,8);
            phase_[n]=change181::detail::fraction(phases());
        }
        layout.factor.assign(22,std::vector<double>(sites));
        for (int i=0; i<22; ++i) {
            layout.kernel[i]=source_.layout.kernel[i];
            for (int n=0; n<sites; ++n)
                layout.factor[i][n]=table[8*layout.kernel[i]+layout.hardware[n]];
        }
    }

    // Regional and local shares drift independently on a circle. The
    // marginal occupancy distribution is unchanged; no tour or destination
    // is prescribed. rms increments use the periods of the former waves.
    void advance_supply() {
        std::normal_distribution<double> unit(0.,1.);
        for (auto& p:regional_) p+=unit(supply_rng_)/20.;
        for (auto& p:phase_) p+=unit(supply_rng_)/12.;
    }

    double supply(int node) const {
        const double nominal=layout.workers[node]==8 ? 2.10 : 1.90;
        const auto& xy=layout.xy[node];
        const int area=int(xy[0]>=.5)+2*int(xy[1]>=.5);
        using change181::detail::occupancy;
        return nominal*(1.-(.32*occupancy(regional_[area])+.13*occupancy(phase_[node])));
    }

public:
    Layout layout{};

    Tape(std::uint64_t seed, const double* table)
        : seed_(seed), source_(seed,table,8), supply_rng_(seed^0xb834f2e4ae146099ULL) {
        layout.n=population();
        provision(table);
        edge190::network(layout,seed);
    }

    Frame frame(int t) {
        if (t<0) throw std::invalid_argument("negative frame");
        std::lock_guard<std::mutex> guard(frame_mutex_);
        while (frames_.size()<=std::size_t(t)) {
            const int k=int(frames_.size());
            const auto base=source_.frame(k);
            Frame f{};
            std::copy_n(base.work,22,f.work);
            std::copy_n(base.input,22,f.input);
            std::copy_n(base.alpha,8,f.alpha);
            std::copy_n(base.beta,8,f.beta);
            if (k) advance_supply();
            f.core.resize(layout.n);
            for (int n=0; n<layout.n; ++n) f.core[n]=supply(n);
            frames_.push_back(f);
        }
        return frames_[t];
    }

    // Each World owns its own demand cursor. Forks may advance in either
    // order without retaining all earlier batches or depending on their age.
    static auto arrivals(int t, demand::Generator& cursor) {
        auto result=std::make_unique<std::vector<Arrival>>();
        result->reserve(1000000);
        cursor.until(7200.*(t+1),[&](const demand::Arrival& a) {
            if (a.source.id<0 || a.source.id>std::numeric_limits<int>::max())
                throw std::overflow_error("source id");
            result->push_back({a.time,std::uint64_t(a.id),a.source.access,a.service,int(a.source.id)});
        });
        return result;
    }
};
} // namespace edge190
