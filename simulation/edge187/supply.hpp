#pragma once
#include <cmath>
#include <random>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <algorithm>
namespace edge187 {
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
