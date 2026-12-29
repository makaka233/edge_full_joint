// Analytical workload for CPU and communication sharing. This translation
// unit is outside the simulator build and is never used to collect RL data.
#include "../../simulation/edge184/frame.hpp"

namespace edge184 {
struct ControlledTape185 {
    Layout layout{};
    int scenario;
    ControlledTape185(uint64_t seed, const double* table, int) : scenario(int(seed)) {
        if (seed<1 || seed>11) throw std::invalid_argument("unknown sharing fixture");
        auto& l=layout;
        for (int n=0;n<32;++n) {
            l.ram[n]=l.ssd[n]=4096.;
            l.workers[n]=scenario==2 ? 12 : 8;
            if (n==31) continue;
            // Directed star: spoke n -> hub 31 uses 2n, return uses 2n+1.
            l.edge[2*n][0]=l.edge[2*n+1][1]=n;
            l.edge[2*n][1]=l.edge[2*n+1][0]=31;
        }
        for (int a=0;a<32;++a) for (int b=0;b<32;++b) if (a!=b) {
            if (a!=31) l.path[a][b][l.len[a][b]++]=2*a;
            if (b!=31) l.path[a][b][l.len[a][b]++]=2*b+1;
        }
        for (double& b:l.rate) b=300.;
        // Test the CPU weight on actual host-adjusted work, not nominal work.
        l.hardware[31]=1;
        for (int i=0;i<22;++i) {
            l.kernel[i]=i;
            for (int n=0;n<32;++n) l.factor[i][n]=table[8*i+l.hardware[n]];
        }
    }
    Frame frame(int t) const {
        Frame f{};
        for (double& x:f.alpha) x=1.;
        for (double& x:f.beta) x=1.;
        for (double& x:f.core) x=t ? 2. : 1.;
        for (double& x:f.work) x=t ? 100. : 8.;
        for (double& x:f.input) x=t ? 600. : 300.;
        if (t) return f; // old requests must never adopt these new payloads
        f.work[1]=f.work[21]=4.;
        if (scenario==2) {
            f.work[0]=12.;
            f.work[1]=6.;
        } else if (scenario==3) {
            f.work[20]=8.+.0663552; // weights on 4 and 8+w0 have ratio 2:1
            f.input[1]=f.input[21]=75.;
            f.work[1]=f.work[21]=2.;
        } else if (scenario==4) {
            f.input[1]=f.input[21]=37.5;
            f.work[1]=f.work[21]=1.;
        } else if (scenario==5 || scenario==9) {
            f.input[21]=1200.; // weights on 300 and 1200 Mbit have ratio 2:1
        } else if (scenario==6) {
            f.input[20]=900.;
            f.work[0]=f.work[20]=4.;
        } else if (scenario==7 || scenario==8) {
            f.work[0]=f.work[20]=24.;
            f.input[1]=f.input[21]=75.;
        } else if (scenario==11) {
            f.input[1]=f.input[21]=1200.;
        }
        return f;
    }
    std::shared_ptr<const std::vector<Arrival>> arrivals(int t) const {
        auto a=std::make_shared<std::vector<Arrival>>();
        if (t) return a;
        const auto append=[&](double at, int ap, int service) {
            a->push_back({at,uint64_t(a->size()),ap,service,ap});
        };
        switch (scenario) {
        case 1: append(0.,0,0); break;
        case 2:
            for (int i=0;i<13;++i) append(0.,i,0);
            break;
        case 3: case 5: append(0.,0,0); append(0.,1,7); break;
        case 4: append(0.,0,0); append(.5,1,7); break;
        case 6: append(0.,31,0); append(0.,31,7); break;
        case 7: case 8: append(7197.,0,0); append(7198.5,1,7); break;
        case 9: append(7195.,0,0); append(7195.,1,7); break;
        case 10: append(7197.,0,0); break;
        case 11: append(0.,0,0); append(1.5,1,7); break;
        }
        return a;
    }
};
} // namespace edge184

#define EDGE185_FIXTURE 1
#define Tape ControlledTape185
#include "../../simulation/edge185/engine.cpp"
#undef Tape
#undef EDGE185_FIXTURE
