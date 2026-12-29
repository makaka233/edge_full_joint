#pragma once
#include <cmath>
#include <random>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>
namespace edge187 {
// A new 2-hour tenancy contract is sampled before the decision. No
// individual busy spells or future changes are known to the policy.
inline int contract(uint64_t seed,int t,int node,int mode) {
    if(mode<13 || mode>15) return mode;
    // Mix the stream key before combining node and period. Raw XOR of
    // consecutive seed and node ids otherwise permutes the same draws.
    uint64_t stream=seed+0x173a431b59a1cfddULL;
    stream=(stream^(stream>>30))*0xbf58476d1ce4e5b9ULL;
    stream=(stream^(stream>>27))*0x94d049bb133111ebULL;
    uint64_t key=(stream^(stream>>31)) ^
        (uint64_t(t)*0x9e3779b97f4a7c15ULL+uint64_t(node));
    key=(key^(key>>30))*0xbf58476d1ce4e5b9ULL;
    key=(key^(key>>27))*0x94d049bb133111ebULL;
    const unsigned draw=unsigned((key^(key>>31))>>61);
    if(mode==13) return draw<2 ? 11 : 8;
    if(mode==14) return draw<2 ? 12 : 8;
    return draw<1 ? 12 : 8;
}
struct Change {
    double time;
    int node;
    double rate;
};

// Conditional alternating renewal workload. Draw iid exponential lengths
// separately in each state, condition their sums on the physical budget,
// then rotate the circle to avoid coordinated starting or ending phases.
inline std::vector<Change> schedule(uint64_t seed,int t,int node,int workers,
                                    double average_total,int mode) {
    mode=contract(seed,t,node,mode);
    constexpr double T=7200.;
    const double start=t*T;
    if(mode==8) return {{start,node,average_total}};
    if((mode!=10 && mode!=11 && mode!=12) || (workers!=8 && workers!=12))
        throw std::invalid_argument("unknown background profile");
    const double low=workers==8 ? 2.10 : 1.90;
    const double high=low*workers;
    if(!(low<=average_total && average_total<=high)) throw std::invalid_argument("capacity budget");
    const double busy=T*(high-average_total)/(high-low);
    if(busy<1.e-8 || T-busy<1.e-8) return {{start,node,average_total}};
    const double typical=mode==10 ? 2. : mode==11 ? 10. : 30.;
    const int n=std::max(1,int(std::round(busy/typical)));
    std::seed_seq keys{uint32_t(seed),uint32_t(seed>>32),uint32_t(0x187afe23U),uint32_t(t),uint32_t(node)};
    std::mt19937_64 rnd(keys);
    auto u=[&](){return ((rnd()>>12)+0.5)*0x1p-52;};
    std::vector<double> spans(2*n);
    double z[2]={};
    for(int j=0;j<2*n;++j) {
        spans[j]=-std::log(u());
        z[j%2]+=spans[j];
    }
    const double seconds[2]={busy,T-busy};
    double phase=u()*T;
    std::vector<Change> out;
    out.reserve(2*n+1);
    for(int j=0;j<2*n;++j) {
        out.push_back({start+std::fmod(phase,T),node,j%2 ? high : low});
        phase+=spans[j]*seconds[j%2]/z[j%2];
    }
    std::sort(out.begin(),out.end(),[](auto a,auto b){return a.time<b.time;});
    if(out.front().time>start) out.insert(out.begin(),Change{start,node,out.back().rate});
    return out;
}
}  // namespace edge187
