// REBUILD184 audit only. No policy, deployment, dispatch or training.
#include "edge184/frame.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#if !defined(AGENTD181_FINITE) || !defined(REBUILD51_OPEN) || defined(AGENTD183)
#error Expected full-rate, finite, open-arrival 184 workload
#endif

template<class T> void fields(const T& x) {
    for (const auto& v:x) std::cout << ' ' << v;
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    const auto seed=std::stoull(argv[1]);
    const int periods=std::stoi(argv[2]);
    double table[256];
    for (double& x:table)
        if (!(std::cin>>x)) return 3;
    edge184::Tape tape(seed,table,7);
    const auto& l=tape.layout;
    std::cout << std::setprecision(17);
    fields(l.ram); fields(l.ssd); fields(l.workers); fields(l.kernel); fields(l.hardware);
    for (const auto& row:l.factor) fields(row);
    std::cout << '\n';
    double free_up[32]{};
    std::uint64_t fingerprint=14695981039346656037ULL, n=0;
    for (int j=0;j<periods;++j) {
        const auto f=tape.frame(j);
        const auto batch=tape.arrivals(j);
        const double end=7200.*(j+1);
        double up=0., residual=0., latest=0.;
        std::uint64_t counts[2][32][8]{};
        for (const auto& a:*batch) {
            if (a.id!=n++ || a.time<end-7200. || a.time>=end ||
                    unsigned(a.access)>=32 || unsigned(a.service)>=8) return 4;
            std::uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fingerprint=(fingerprint^bits)*1099511628211ULL;
            fingerprint=(fingerprint^(std::uint64_t(a.user)*256+a.access*8+a.service))*1099511628211ULL;
            // A dedicated, open-loop FCFS uplink per AP. Completed replies
            // use a different line and can never delay an upload.
            double& u=free_up[a.access];
            u=std::max(u,a.time)+f.input[model::START[a.service]]/300.;
            const double delta=(u-a.time)-residual;
            const double next=up+delta;
            residual=(next-up)-delta;
            up=next;
            latest=std::max(latest,u);
            ++counts[u>end-60.][a.access][a.service];
        }
        std::cout << fingerprint << ' ' << up << ' ' << latest;
        fields(f.core); fields(f.alpha); fields(f.beta); fields(f.work); fields(f.input);
        for (const auto& block:counts) for (const auto& row:block) fields(row);
        std::cout << '\n';
    }
}
