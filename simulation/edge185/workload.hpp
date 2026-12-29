#pragma once
// Demand, topology, input bytes and CPU inventory only. The FCFS time
// engine is neither linked nor invoked. All allocations use GPS.
#include "../edge184/frame.hpp"
namespace edge185 {
constexpr int tree_levels=3;  // 128^3 > largest gallery (20*65536)
constexpr int shortlist=4;    // four complete candidate comparisons
constexpr double reference_op=3072.;
constexpr double reference_pre=720.;
constexpr double reference_overhead=768.;
constexpr double min_stage=768.*480./4*reference_pre/1.e9;
struct Workload final: edge184::Tape {
    using edge184::Tape::Tape;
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
