#pragma once
#include "demand.hpp"
#include "scenario.hpp"
#ifdef AGENTD181
#include "demand181.hpp"
#endif
#include <numeric>

#if !defined(REBUILD25_ACCEPTANCE) || !defined(REBUILD29_ACCEPTANCE)
#error "REBUILD30 requires the paired demand and accounting build"
#endif

namespace resource30 {
// A request stores its arrival frame. Queues can therefore contain work from
// several catalogs, even after a restore. No future frames are precomputed.
struct Frame {
    std::array<double,32> cpu{};
    std::array<double,8> alpha{}, beta{};
    std::array<double,22> work{}, input{};
    double reference=0;

    void derive() {
        for (int s=0;s<8;++s) {
            const int first=model::START[s], end=first+model::LEN[s];
            for (int k=first;k<end;++k) {
                work[k]=model::WORK[k]*alpha[s]*beta[s];
                // Only the index-to-verification message has a 64-byte header.
                const double header=k==end-1 ? 512.e-6 : 0.;
                input[k]=k==first ? model::INPUT[k] :
                         header+(model::INPUT[k]-header)*alpha[s];
            }
        }
        reference=*std::min_element(work.begin(),work.end());
    }
};

struct Profile {
#ifdef AGENTD181
    int change181_mode=0;
    std::array<double,32> undiminished181{};
#endif
#ifdef AGENTD179
    bool alternate179=false;
#endif
    std::array<double,32> ram{},ssd{};
    std::vector<Frame> frames;
    uint64_t seed=0;

    Profile() {
        // Raw tape clients that do not open a generated environment.
        std::copy_n(model::NODE_RAM,32,ram.begin());
        std::copy_n(model::NODE_SSD,32,ssd.begin());
        Frame base;
        std::copy_n(model::CPU,32,base.cpu.begin());
        base.alpha.fill(1.);
        base.beta.fill(1.);
        base.derive();
        frames.push_back(base);
    }
    void reset(uint64_t demand_seed) {
        seed=demand_seed;
        demand::Random random(seed ^ 0x3a75b923c866a107ULL);
        struct Group {int count; double memory,disk;};
#if defined(REBUILD111)
#ifndef REBUILD110
#error "REBUILD111 requires the REBUILD110 stage catalog"
#endif
        // Preserve the shuffled slots and totals. Each empty node fits S1/S8.
        constexpr Group groups[]={{3,24,256},{6,26,256},{3,32,384},
                                  {4,24,384},{8,24,424},{4,24,640},
                                  {1,36,640},{3,40,640}};
        static_assert([](const auto& quotas) {
            int count=0;
            double ram_total=0, disk_total=0;
            for (const auto& g:quotas) {
                count+=g.count;
                ram_total+=g.count*g.memory;
                disk_total+=g.count*g.disk;
                if (g.memory<model::STAGE_RAM[0]+model::STAGE_RAM[1] ||
                    g.disk<model::STAGE_SSD[0]+model::STAGE_SSD[1]) return false;
            }
            return count==32 && ram_total==864 && disk_total==13504;
        }(groups), "REBUILD111 node quotas or minimum service coverage changed");
#else
#ifdef REBUILD47_CAPACITY
        constexpr Group groups[]={{3,24,192},{6,32,256},{3,40,384},
                                  {4,16,384},{8,20,448},{4,24,640},{4,40,640}};
#else
        constexpr Group groups[]={{3,20,128},{6,24,128},{3,28,128},
                                  {4,16,320},{8,16,384},{4,16,448},{4,32,384}};
#endif
#endif
        std::array<int,32> nodes{};
        std::iota(nodes.begin(),nodes.end(),0);
        std::shuffle(nodes.begin(),nodes.end(),random.engine);
        int i=0;
        for (const auto& group:groups) for (int j=0;j<group.count;++j) {
            const int n=nodes.at(i++);
            ram[n]=group.memory;
            ssd[n]=group.disk;
        }
        frames.clear();
#ifdef AGENTD179
        if(alternate179)std::rotate(ssd.begin(),ssd.begin()+9,ssd.end());
#endif
#ifdef AGENTD182
        if(change181_mode) {
            // Independently provision RAM and disk. One inventory per flow.
            // The 23 slots originally >=384 stay >=336. Every empty
            // node holds a compute stage, so distinct hosts suffice for
            // a coverage witness without conditioning on sampled policies.
            demand::Random storage(seed ^ 0x2aa175b4d379b783ULL);
            for (int j=31;j>0;--j)
                std::swap(ssd[j],ssd[std::min(j,int(storage.unit()*(j+1)))]);
            for (int j=0;j<32;++j) {
                ram[j]=std::max(22.,ram[j]+2*(std::min(4,int(storage.unit()*5))-2));
                ssd[j]+=16*(std::min(6,int(storage.unit()*7))-3);
            }
        }
#endif
        advance();
    }
    void advance() {
        // Separate stream per boundary, independent of arrivals and actions.
        demand::Random random((seed ^ 0x923132c487b21a5dULL)
                              +frames.size()*0x9e3779b97f4a7c15ULL);
        const bool first=frames.empty();
        Frame next=first ? Frame{} : frames.back();
#ifdef AGENTD181
        if(!first && (change181_mode&2)) next.cpu=undiminished181;
#endif
        for (int n=0;n<32;++n)
            if (first || random.unit()<1./24) {
                int basis=n;
#ifdef AGENTD179
                if(alternate179)basis=(n+13)%32;
#endif
                next.cpu[n]=model::CPU[basis]*(.85+.30*random.unit());
            }
        for (int s=0;s<8;++s) {
            if (!first && random.unit()>=1./36) continue;
            next.alpha[s]=.85+.30*random.unit();
            next.beta[s]=.90+.20*random.unit();
        }
#ifdef AGENTD181
        if(change181_mode&2){
            undiminished181=next.cpu;
            for(int n=0;n<32;++n)
                next.cpu[n]=change181::cpu(seed, int(frames.size()), n, undiminished181[n]);
        }
#endif
        next.derive();
        frames.push_back(next);
    }
};
} // namespace resource30
