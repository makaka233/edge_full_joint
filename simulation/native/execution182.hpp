#pragma once
#include "scenario.hpp"
#include <algorithm>
#include <cstdint>
#include <random>

// Only the amount of work changes. Every node can execute every stage.
// This table belongs to one physical flow, independently of the time-varying
// work catalog, graph, demand process and queues.
struct Execution182 {
    double factor[model::STAGE_COUNT][32];

    Execution182() { reset(0,false); }

    void reset(std::uint64_t seed, bool enabled) {
        if (!enabled) {
            for (auto& row:factor) std::fill_n(row,32,1.);
            return;
        }
        std::mt19937_64 random(seed ^ 0x73fb8da817325bcaULL);
        auto draw=[&](std::uint64_t n) {
            std::uint64_t x;
            do { x=random(); } while (x<(std::uint64_t(0)-n)%n);
            return int(x%n);
        };
        int family[32];
        for (int i=0;i<32;++i) family[i]=i/8;
        for (int i=32;i>1;--i) std::swap(family[i-1],family[draw(i)]);
        for (auto& row:factor) {
            const int first=draw(4), second=(first+1+draw(3))%4;
            for (int n=0;n<32;++n)
                row[n]=family[n]==first ? .25 : family[n]==second ? .625 : 1.;
        }
    }
};
