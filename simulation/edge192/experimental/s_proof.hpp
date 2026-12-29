#pragma once
// Only in the isolated s_proof build. Never bypass a failed draw by
// dropping a node. A failed support or replay check aborts the experiment.
#include "s_race.hpp"
#include "s_score.hpp"
#include <algorithm>
#include <vector>
#include <stdexcept>

namespace e192 {
struct SProof {
    enum Mode { legacy=0, race=1, scored=2, playback=3 };
    int mode=legacy, arm=0;
    std::vector<double> logits;
    // Only the independent small replay uses this table. Values are
    // committed decisions on a specific trace, never deployment labels.
    std::vector<int> frozen;
    std::uint64_t ties=0, decisions=0;
    void begin(int which, int side, const int* actions, std::uint64_t count) {
        if (mode!=legacy || decisions || which<race || which>playback ||
            (side!=0 && side!=1) || (which==playback ? (!count || !actions) : (count || actions)))
            throw std::invalid_argument("invalid isolated dispatch mode");
        mode=which;
        arm=side;
        if (count) frozen.assign(actions,actions+count);
    }
    void start(std::size_t n) {
        ++decisions;
        if (mode==race || mode==scored) logits.resize(n);
    }
    int select(std::uint64_t seed, std::uint64_t request, int stage, const std::vector<int>& nodes) {
        int node = -1;
        if (mode==playback) {
            if (request >= frozen.size()/22 || stage<0 || stage>=22)
                throw std::runtime_error("request or stage absent in replay");
            node=frozen[22*request+stage];
        } else {
            const auto result=srace::choose(seed,request,arm,stage,nodes.data(),logits.data(),int(nodes.size()));
            if (result.status!=srace::Status::ok) throw std::runtime_error("S race support failure");
            node=result.node;
            ties+=result.ties;
        }
        const auto at=std::find(nodes.begin(),nodes.end(),node);
        if (at==nodes.end()) throw std::runtime_error("S action absent from deployment");
        return int(at-nodes.begin());
    }
};
} // namespace e192
