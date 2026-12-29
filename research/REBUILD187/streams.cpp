// REBUILD187. Read-only physical generator for lower.py. No policy or queues.
#include "edge185/workload.hpp"
#include "edge187/supply.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#if !defined(AGENTD181_FINITE) || !defined(REBUILD51_OPEN) || defined(AGENTD183)
#error Expected the full-rate, finite, asynchronous workload
#endif

template<class T> void fields(const T& x) {
    for (const auto& v:x) std::cout << ' ' << v;
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=std::stoull(argv[1]);
    const int periods=std::stoi(argv[2]);
    const int mode=std::stoi(argv[3]);
    if (mode!=8 && (mode<10 || mode>15)) return 9;
    double table[256];
    for (double& x:table)
        if (!(std::cin>>x)) return 3;
    // The engine's release stream is always asynchronous (8). Only the
    // separate background process uses the recorded training mode.
    edge185::Workload tape(seed,table,8);
    const auto& l=tape.layout;
    std::cout << std::setprecision(17);
    fields(l.ram); fields(l.ssd); fields(l.workers); fields(l.kernel); fields(l.hardware);
    for (const auto& row:l.factor) fields(row);
    std::cout << '\n';
    std::uint64_t fingerprint=14695981039346656037ULL, n=0;
    for (int j=0;j<periods;++j) {
        const auto f=tape.frame(j);
        const auto batch=tape.arrivals(j);
        const double start=7200.*j, end=start+7200.;
        double supply[32]{}, low[32]{}, changes[32]{}, contract[32]{};
        for (int node=0;node<32;++node) {
            const int m=l.workers[node];
            const double mean=m*f.core[node], peak=m*(m==8 ? 2.10 : 1.90);
            const int kind=edge187::contract(seed,j,node,mode);
            if (kind!=8 && kind!=10 && kind!=11 && kind!=12) return 10;
            contract[node]=kind==8 ? 0. : kind==10 ? 2. : kind==11 ? 10. : 30.;
            const auto events=edge187::schedule(seed,j,node,m,mean,mode);
            if (events.empty() || events.front().time!=start) return 4;
            for (std::size_t p=0;p<events.size();++p) {
                const auto& e=events[p];
                const double dt=(p+1<events.size() ? events[p+1].time : end)-e.time;
                if (!(dt>=0. && e.node==node && e.rate>=1. && e.rate<=peak)) return 5;
                supply[node]+=dt*e.rate;
                if (e.rate<mean) low[node]+=dt;
            }
            if (std::abs(supply[node]-mean*7200.)>2.e-8*7200.) return 6;
            changes[node]=double(events.size()-1);
        }
        std::uint64_t counts[8][32][8]{};
        const auto first=n;
        std::vector<unsigned char> seen(batch->size());
        for (const auto& a:*batch) {
            ++n;
            if (a.id-first>=seen.size() || seen[a.id-first]++ || a.time<start || a.time>=end ||
                    unsigned(a.access)>=32 || unsigned(a.service)>=8) return 7;
            std::uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fingerprint=(fingerprint^bits)*1099511628211ULL;
            fingerprint=(fingerprint^(std::uint64_t(a.user)*256+a.access*8+a.service))*1099511628211ULL;
            const int bin=int((a.time-start)/900.);
            if (unsigned(bin)>=8) return 8;
            ++counts[bin][a.access][a.service];
        }
        std::cout << fingerprint;
        fields(f.core); fields(f.alpha); fields(f.beta); fields(f.work); fields(f.input);
        fields(supply); fields(low); fields(changes); fields(contract);
        for (const auto& window:counts) for (const auto& ap:window) fields(ap);
        std::cout << '\n';
    }
}
