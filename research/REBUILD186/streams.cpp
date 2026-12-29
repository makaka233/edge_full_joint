// REBUILD186 asynchronous audit only. No policy, deployment, dispatch or training.
#include "edge185/workload.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#if !defined(AGENTD181_FINITE) || !defined(REBUILD51_OPEN) || defined(AGENTD183)
#error Expected full-rate, finite, open-arrival 185 workload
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
        const double end=7200.*(j+1);
        std::uint64_t counts[2][32][8]{};
        const auto first=n;
        std::vector<unsigned char> seen(batch->size());
        for (const auto& a:*batch) {
            ++n;
            if (a.id-first>=seen.size() || seen[a.id-first]++ || a.time<end-7200. || a.time>=end ||
                    unsigned(a.access)>=32 || unsigned(a.service)>=8) return 4;
            std::uint64_t bits;
            std::memcpy(&bits,&a.time,sizeof(bits));
            fingerprint=(fingerprint^bits)*1099511628211ULL;
            fingerprint=(fingerprint^(std::uint64_t(a.user)*256+a.access*8+a.service))*1099511628211ULL;
            // Birth time only. No action, service prediction, or queue.
            ++counts[a.time>end-60.][a.access][a.service];
        }
        std::cout << fingerprint;
        fields(f.core); fields(f.alpha); fields(f.beta); fields(f.work); fields(f.input);
        for (const auto& block:counts) for (const auto& row:block) fields(row);
        std::cout << '\n';
    }
}
