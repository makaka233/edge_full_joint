// Observation only. Included before native_exact.cpp in a private probe build.
#include "scenario.hpp"
#include <stdexcept>
#include <cstdint>
struct EbTick {double ready,cpu;};
static thread_local EbTick* eb_trace=nullptr;
static thread_local uint8_t* eb_node=nullptr;
static thread_local int eb_size=0;
extern "C" __declspec(dllexport) void eb_bind(EbTick* tick,uint8_t* nodes,int count) {
    eb_trace=tick;
    eb_node=nodes;
    eb_size=count;
}

template<class Q>
inline void eb_admit(const Q& q,double now,int idx,int hop,double work) {
    using namespace model;
    if(q.id<0||q.id>=eb_size||q.stage<0||q.stage>=3)
        throw std::runtime_error("observation index");
    const int i=q.id*3+q.stage;
    const int k=STAGES[START[q.service]+q.stage];
    if(idx>=136) {
        if(idx!=136+q.access||q.stage!=0||work!=INPUT[k])
            throw std::runtime_error("wireless identity");
        return;
    }
    const int src=q.stage?int(eb_node[i-1])-1:q.access;
    const int dst=q.dest;
    if(src<0||src!=q.src||dst<0||dst>=32)
        throw std::runtime_error("previous CPU identity");
    const int n=ROUTE_L[src][dst];
    if(hop==0) {
        if(eb_node[i]) throw std::runtime_error("duplicate dispatch");
        eb_trace[i].ready=now;
        eb_node[i]=uint8_t(dst+1);
    }
    if(eb_node[i]!=dst+1) throw std::runtime_error("destination changed");
    if(idx<32) {
        if(idx!=dst||hop!=n||work!=WORK[k]) throw std::runtime_error("CPU identity");
        eb_trace[i].cpu=now;
    } else if(hop<0||hop>=n||idx!=32+ROUTE[src][dst][hop]||work!=INPUT[k]||
              (q.stage&&work!=OUTPUT[STAGES[START[q.service]+q.stage-1]])) {
        throw std::runtime_error("intermediate traffic");
    }
}
