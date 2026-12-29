#pragma once
// Demand, topology, input bytes and CPU inventory only. The FCFS time
// engine is neither linked nor invoked. All allocations use GPS.
#include "../edge184/frame.hpp"
namespace edge185 {
constexpr int tree_levels=3;  // 128^3 > largest gallery (20*65536)
constexpr int shortlist=2;    // two complete candidate comparisons
constexpr double reference_op=3072.;
constexpr double reference_pre=720.;
constexpr double reference_overhead=768.;
constexpr double min_stage=768.*480./4*reference_pre/1.e9;
struct Workload final: edge184::Tape {
    // Each external mark fixes the emitting source and service, not the
    // completion or routing result. Different producers are independent
    // unless they share a trigger domain. The number of ROI requests per
    // trigger may be zero, one or several. A customer request keeps its
    // original timestamp. This is a release process, not buffered service.
    using Batch=std::vector<edge184::Arrival>;
    using Handle=std::shared_ptr<const Batch>;
    double offset[4][3]{};
    int mode_;
    std::mutex release_mutex;
    std::vector<std::weak_ptr<const Batch>> released;
    Handle last[2];
    Workload(uint64_t seed,const double* table,int mode=7)
        : edge184::Tape(seed,table,7), mode_(mode) {
        if (mode<7 || mode>9) throw std::invalid_argument("release process");
        std::mt19937_64 clock(seed^0x433c0c870176bef5ULL);
        for (auto& group:offset) for (double& p:group)
            p=double(clock()>>11)*0x1p-53;
    }
    Handle arrivals(int t) {
        if (mode_==8) return edge184::Tape::arrivals(t);
        std::lock_guard<std::mutex> guard(release_mutex);
        if(t<0) throw std::invalid_argument("negative release time");
        if (static_cast<size_t>(t)<released.size()) {
            auto a=released[t].lock();
            if (!a) throw std::logic_error("released batch expired");
            return a;
        }
        if(static_cast<size_t>(t)!=released.size()) throw std::logic_error("release order");
        last[t%2].reset();
        auto src=edge184::Tape::arrivals(t);
        auto out=std::make_shared<Batch>(*src);
        constexpr int seconds[3]={8,6,16};
        for(auto& a:*out) if(a.user<460) {
            const int g=mode_==9 ? 0 : a.access/8;
            const int k=a.service-5;
            if(unsigned(k)>=3 || unsigned(g)>=4) throw std::logic_error("equipment type");
            const int period=seconds[k];
            const auto tick=std::floor(a.time/period);
            a.time=(tick+offset[g][k])*period;
            if(a.time<(7200.*t) || a.time>=7200.*(t+1)) throw std::logic_error("period drift");
        }
        std::sort(out->begin(),out->end(),[](const auto& a,const auto& b){
            return a.time<b.time || (a.time==b.time && a.id<b.id);
        });
        // IDs remain the identities of the same requests in the reference
        // point process, not order statistics of the new release times.
        released.emplace_back(out);
        last[t%2]=out;
        return out;
    }
    edge184::Frame frame(int t) {
        auto f=edge184::Tape::frame(t);
        for(int s=0;s<8;++s) {
            const int first=model::START[s], last=first+model::LEN[s]-1;
            const int j=last-1;
            const double units=f.work[last]/3840.;
            // For each stage the reference work is multiplied exactly once
            // by actual/reference from the pinned operator catalog.
            f.work[j]=units*(reference_overhead+tree_levels*reference_op
                             +(first==j ? reference_pre : 0.));
            f.work[last]=units*(reference_overhead+shortlist*reference_op);
        }
        return f;
    }
};
} // namespace edge185
