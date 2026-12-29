#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <vector>
#include "../native/resource_profile.hpp"
#include "../native/network181.hpp"
#include "../native/execution183.hpp"

#if defined(AGENTD183) || defined(AGENTD183_P3) || !defined(AGENTD182) || !defined(REBUILD111)
#error "184 requires the full-rate 182 physical definitions, without 183 time or CPU scaling"
#endif

namespace edge184 {

struct Arrival {
    double time; // absolute seconds from the beginning of this physical flow
    std::uint64_t id;
    int access, service;
    int user=0;
};

struct Frame {
    double core[32]; // effective Gcycles/s per worker, background included
    double work[22], input[22]; // Gcycles before hardware adjustment, Mbit
    double alpha[8], beta[8]; // exact active-point ratio, cycles-per-point factor
};

struct Layout {
    int workers[32], kernel[22], hardware[32];
    int len[32][32], path[32][32][32], edge[104][2];
    double ram[32], ssd[32], factor[22][32], rate[104]; // GiB, GiB, work multiplier, Mbit/s
};

namespace detail184 {

constexpr int width[8]  = {640,768,800,800,768,800,848,640};
constexpr int height[8] = {480,480,480,600,480,480,480,480};
constexpr int raw[8]    = {5,5,3,3,3,3,5,5};
constexpr int dense[8]  = {32,32,24,24,32,32,32,32};
constexpr int library[8]= {14,18,20,14,20,18,18,14};

// REBUILD24 visual matching with REBUILD110 reference-library counts.
// Verify that the engine's deployment masks use exactly these inventories.
constexpr bool catalog() {
    for (int s=0;s<8;++s) {
        const int k=model::START[s], m=library[s];
        const bool split=s!=0 && s!=7;
        const int i=k+int(split), v=i+1;
        if (model::LEN[s]!=2+int(split)) return false;
        if (split && (model::STAGE_RAM[k]!=2 || model::STAGE_SSD[k]!=4)) return false;
        if (model::STAGE_RAM[i]!=m+2 || model::STAGE_SSD[i]!=m+4 ||
            model::STAGE_RAM[v]!=8 || model::STAGE_SSD[v]!=16*m+8) return false;
    }
    return true;
}
static_assert(catalog(), "inconsistent stage RAM or SSD catalog");

inline void hardware(Layout& out, std::uint64_t seed, const double* table) {
    if (!table) throw std::invalid_argument("missing 32x8 hardware work table");
    for (int i=0;i<32*8;++i)
        if (!std::isfinite(table[i]) || table[i]<=0.)
            throw std::invalid_argument("invalid hardware work multiplier");
    // Preserve the hardware assignment stream. A service chain uses one
    // compatible software version across its distinct processing kernels.
    // All multipliers come from the row-major [kernel][hardware] table.
    std::mt19937_64 hosts(seed ^ 0x0c4add891034a5c7ULL);
    std::mt19937_64 jobs(seed ^ 0x95fda18bb2009306ULL);
    for (int n=0;n<32;++n) {
        out.hardware[n]=n/4;
        if (model::CPU[n]!=18 && model::CPU[n]!=27)
            throw std::logic_error("unknown nominal CPU class");
        out.workers[n]=model::CPU[n]==18 ? 8 : 12;
    }
    Execution183::shuffle(out.hardware,hosts);
    for (int s=0;s<8;++s) {
        const int version=Execution183::draw(jobs,8);
        const int first=model::START[s];
        const bool split=model::LEN[s]==3;
        out.kernel[first]=(split ? 0 : 8)+version; // P or fused PI
        if (split) out.kernel[first+1]=16+version; // I
        out.kernel[first+model::LEN[s]-1]=24+version; // V
    }
    for (int i=0;i<22;++i) {
        for (int n=0;n<32;++n)
            out.factor[i][n]=table[8*out.kernel[i]+out.hardware[n]];
    }
}

inline void network(Layout& out, std::uint64_t seed) {
    // Keep only the 181 graph endpoints. Its old rates and paths do not
    // apply after replacing the available share of each physical link.
    Network181 graph;
    graph.reset_network181(seed,true);
    std::mt19937_64 rng(seed ^ 0x51f629028e342db7ULL);
    constexpr int inf=1<<26;
    int distance[32][32], first[32][32], order[32];
    for (int u=0;u<32;++u) {
        order[u]=u;
        for (int v=0;v<32;++v) {
            distance[u][v]=out.len[u][v]=u==v ? 0 : inf;
            first[u][v]=-1;
            std::fill_n(out.path[u][v],32,-1);
        }
    }
    for (int e=0;e<104;++e) {
        const int u=graph.endpoints181[e][0], v=graph.endpoints181[e][1];
        out.edge[e][0]=u;
        out.edge[e][1]=v;
        if (e%2==0) {
            // REBUILD61 stores 80% of nominal. Recover 2500/5000/10000
            // before applying exactly one 75%, 85% or 95% reservation.
            const int nominal=int(model::BANDWIDTH[e]*1.25);
            if (nominal!=2500 && nominal!=5000 && nominal!=10000)
                throw std::logic_error("unexpected link tier");
            const int rate=nominal*(15+2*Execution183::draw(rng,3))/20;
            out.rate[e]=out.rate[e+1]=rate;
        }
        // 500*lcm(15,17,19) is divisible by every possible effective rate.
        constexpr int scale=500*15*17*19;
        distance[u][v]=scale/int(out.rate[e]);
        out.len[u][v]=1;
        first[u][v]=e;
    }
    Execution183::shuffle(order,rng);
    for (int k:order) for (int u=0;u<32;++u) for (int v=0;v<32;++v) {
        const int cost=distance[u][k]+distance[k][v];
        const int hops=out.len[u][k]+out.len[k][v];
        if (cost<distance[u][v] || (cost==distance[u][v] && hops<out.len[u][v])) {
            distance[u][v]=cost;
            out.len[u][v]=hops;
            first[u][v]=first[u][k];
        }
    }
    for (int u=0;u<32;++u) for (int v=0;v<32;++v) {
        if (out.len[u][v]>=32) throw std::logic_error("unreachable destination");
        int at=u;
        for (int h=0;h<out.len[u][v];++h) {
            const int e=first[at][v];
            if (e<0 || out.edge[e][0]!=at) throw std::logic_error("broken directed path");
            out.path[u][v][h]=e;
            at=out.edge[e][1];
        }
        if (at!=v) throw std::logic_error("incorrect destination");
    }
}

inline Frame derive(std::uint64_t seed, int t, const resource30::Frame& source) {
    Frame f{};
    for (int n=0;n<32;++n) {
        // Only consume the original alpha/beta streams. Never reuse source.cpu
        // or multiply a previous frame's available capacity a second time.
        f.core[n]=change181::cpu(seed,t,n,model::CPU[n]==18 ? 2.10 : 1.90);
    }
    for (int s=0;s<8;++s) {
        const int k=model::START[s];
        const bool split=model::LEN[s]==3;
        const int i=k+int(split), v=i+1;
        const int pixels=width[s]*height[s];
        // Resampling can increase the number of processed points. The raw
        // sensor payload and the 64-byte index header do not scale with it.
        // Half-resolution grid, aligned to 8-cell descriptor blocks.
        const int points=8*int(std::lround(pixels*source.alpha[s]/32.));
        f.alpha[s]=4.*points/pixels;
        f.beta[s]=source.beta[s];
        f.input[k]=8.*(pixels*raw[s])/1.e6;
        if (split) {
            f.work[k]=720.*points*f.beta[s]/1.e9;
            f.input[i]=8.*(16*points)/1.e6;
        }
        f.work[i]=(split ? 3840. : 4560.)*points*f.beta[s]/1.e9;
        f.input[v]=8.*(dense[s]*points+64)/1.e6;
        f.work[v]=3840.*points*f.beta[s]/1.e9;
    }
    return f;
}
} // namespace detail184

class Tape {
    using Batch=std::vector<Arrival>;
    using Handle=std::shared_ptr<const Batch>;
    const std::uint64_t seed_;
    demand::Generator generator_;
    resource30::Profile resources_;
    std::mutex frame_lock_, arrival_lock_;
    std::vector<std::weak_ptr<const Batch>> generated_;
    Handle recent_[2];

public:
    Layout layout{};

    explicit Tape(std::uint64_t seed, const double* table, int mode=7)
        : seed_(seed), generator_(seed) {
        if (mode!=7) throw std::invalid_argument("unsupported physical mode");
        detail184::hardware(layout,seed,table);
#ifndef EDGE190
        detail184::network(layout,seed);
#endif
        resources_.change181_mode=mode;
        resources_.reset(seed);
        std::copy_n(resources_.ram.begin(),32,layout.ram);
        std::copy_n(resources_.ssd.begin(),32,layout.ssd);
    }

    Frame frame(int t) {
        if (t<0) throw std::invalid_argument("negative frame");
        std::lock_guard<std::mutex> guard(frame_lock_);
        while (resources_.frames.size()<=std::size_t(t)) resources_.advance();
        return detail184::derive(seed_,t,resources_.frames[t]);
    }

    // Only the simulator requests the current period after an action. No
    // generator data enters observations. A caller may hold an older batch
    // while a faster fork advances. A released, evicted batch is never
    // silently regenerated from a different clock state.
    Handle arrivals(int t) {
        if (t<0) throw std::invalid_argument("negative period");
        std::lock_guard<std::mutex> guard(arrival_lock_);
        if (std::size_t(t)<generated_.size()) {
            auto old=generated_[t].lock();
            if (!old) throw std::out_of_range("released arrival batch, rebuild from flow seed");
            return old;
        }
        while (generated_.size()<=std::size_t(t)) {
            const auto j=generated_.size();
            recent_[j%2].reset();
            auto batch=std::make_shared<Batch>();
            batch->reserve(1000000); // allocation hint, never a request limit
            generator_.until(7200.*(j+1),[&](const demand::Arrival& a) {
                if (a.source.id>std::numeric_limits<int>::max())
                    throw std::overflow_error("source ID outside arrival ABI");
                int access=a.source.access, service=a.service;
                const int user=int(a.source.id);
#ifndef EDGE190
                change181::remap(seed_,a.time,user,access,service);
#endif
                batch->push_back({a.time,std::uint64_t(a.id),access,service,user});
            });
            recent_[j%2]=batch;
            generated_.emplace_back(batch);
        }
        return recent_[t%2];
    }
};

} // namespace edge184
