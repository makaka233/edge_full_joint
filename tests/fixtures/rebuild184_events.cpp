// Compiled only by tests/test_rebuild184_events.py. Supply a tiny deterministic
// source to the unchanged production event engine. This translation unit is
// outside both production source directories and never linked into training.
#include "../../simulation/edge184/frame.hpp"

namespace edge184 {
struct ControlledTape184 {
    Layout layout{};
    int scenario;
    ControlledTape184(uint64_t seed, const double*, int) : scenario(int(seed)) {
        if (seed<1 || seed>7) throw std::invalid_argument("unknown event fixture");
        auto& l=layout;
        for (int n=0;n<32;++n) {
            l.ram[n]=l.ssd[n]=4096.;
            l.workers[n]=scenario==2 ? 12 : 8;
            if (n==31) continue;
            // A full-duplex star with one distinct AP on each spoke.
            l.edge[2*n][0]=l.edge[2*n+1][1]=n;
            l.edge[2*n][1]=l.edge[2*n+1][0]=31;
        }
        for (int a=0;a<32;++a) for (int b=0;b<32;++b) if (a!=b) {
            if (a!=31) l.path[a][b][l.len[a][b]++]=2*a;
            if (b!=31) l.path[a][b][l.len[a][b]++]=2*b+1;
        }
        for (double& x:l.rate) x=300.;
        for (auto& row:l.factor) for (double& x:row) x=1.;
    }
    Frame frame(int t) const {
        Frame f{};
        for (auto& x:f.alpha) x=1.;
        for (auto& x:f.beta) x=1.;
        for (auto& x:f.core) x=t ? 2. : 1.;
        for (auto& x:f.work) x=t ? 100. : 1.;
        for (auto& x:f.input) x=t ? 600. : 300.;
        if (!t && (scenario==3 || scenario==4 || scenario==7)) f.work[0]=4.;
        if (scenario==3) f.work[1]=f.work[21]=.25;
        return f;
    }
    std::shared_ptr<const std::vector<Arrival>> arrivals(int t) const {
        auto out=std::make_shared<std::vector<Arrival>>();
        if (t) return out;
        const auto add=[&](double at, int access, int service) {
            out->push_back({at,uint64_t(out->size()),access,service,access});
        };
        if (scenario<=2) {
            for (int n=0;n<=layout.workers[31];++n) add(0.,n,0);
        } else if (scenario==3) {
            for (int n=0;n<9;++n) add(0.,n,n<7 ? 0 : 7);
        } else if (scenario==4 || scenario==7) {
            for (int n=0;n<9;++n) add(7197.,n,0);
            add(7198.5,9,0);
        } else {
            add(scenario==5 ? 7196. : 7196.-1.e-6,0,0);
        }
        return out;
    }
};
} // namespace edge184

#define Tape ControlledTape184
#include "../../simulation/edge184/engine.cpp"
#undef Tape
