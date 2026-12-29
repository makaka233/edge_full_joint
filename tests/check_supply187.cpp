// Standalone, deterministic REBUILD187 checks. A controlled external source
// replaces only the tape. Use the production supply, GPS, limits and ABI.
#include "../simulation/edge184/frame.hpp"
#include "../simulation/edge187/supply.hpp"
#include <iomanip>
#include <iostream>
#include <string>

namespace edge184 {
struct SupplyFixture187 {
    Layout layout{};
    uint64_t seed;
    SupplyFixture187(uint64_t id, const double*, int mode):seed(id) {
        if (mode!=8) throw std::runtime_error("expected asynchronous source");
        auto& l=layout;
        for (int n=0;n<32;++n) {
            l.workers[n]=8;
            l.ram[n]=l.ssd[n]=4096.;
            if (n==31) continue;
            l.edge[2*n][0]=l.edge[2*n+1][1]=n;
            l.edge[2*n][1]=l.edge[2*n+1][0]=31;
        }
        for (int a=0;a<32;++a) for (int b=0;b<32;++b) if (a!=b) {
            if (a!=31) l.path[a][b][l.len[a][b]++]=2*a;
            if (b!=31) l.path[a][b][l.len[a][b]++]=2*b+1;
        }
        for (auto& r:l.rate) r=300.;
        for (auto& row:l.factor) for (auto& x:row) x=1.;
        if (seed==187001) l.factor[0][31]=.5;
    }
    Frame frame(int t) const {
        Frame f{};
        for (double& c:f.core) c=t ? 2. : 1.;
        for (double& w:f.work) w=t ? 100. : 8.;
        for (double& p:f.input) p=t ? 600. : 300.;
        for (double& x:f.alpha) x=1.;
        for (double& x:f.beta) x=1.;
        if (!t) {
            // Keep downstream work on a separate resource in the hand cases.
            f.input[1]=f.input[21]=3000.;
            if (seed==187001) f.work[20]=8.+.0663552;
            if (seed==187004 || seed==187039) {
                f.work[0]=1000.;
                f.work[1]=10.;
                f.input[1]=75.;
            }
            if (seed==187005 || seed==187012) f.work[0]=60000.;
        }
        return f;
    }
    std::shared_ptr<const std::vector<Arrival>> arrivals(int t) const {
        auto out=std::make_shared<std::vector<Arrival>>();
        if (!t && (seed==187004 || seed==187005 || seed==187039 || seed==187012))
            out->push_back({seed==187004 || seed==187039 ? 7189. : 7198.,0,31,0,460});
        return out;
    }
};
} // namespace edge184

#define EDGE187_FIXTURE 1
#define Tape SupplyFixture187
#include "../simulation/edge187/engine.cpp"
#undef Tape
#undef EDGE187_FIXTURE

namespace {
using edge187::Change;
using edge187::Matrix;
using edge187::Output;
using edge187::World;
using Schedule=std::vector<Change>;
constexpr int width=10+2*3024+2*22*136+22*32*32+22*32+8*32*8;
constexpr double span=7200.;
double max_error=0.;
std::array<double,256> table;
void demand_true(bool condition,const char* name) {
    if (!condition) throw std::runtime_error(name);
}
void check(double actual,double expected,const char* name,double eps=1.e-8) {
    const double error=std::abs(actual-expected);
    if (!std::isfinite(error) || error>eps) {
        std::cerr<<std::setprecision(17)<<name<<" expected "<<expected<<" got "<<actual<<'\n';
        throw std::runtime_error(name);
    }
    max_error=std::max(max_error,error);
}
std::array<uint8_t,704> place(int first,int final) {
    std::array<uint8_t,704> x{};
    for (int i=0;i<22;++i) x[i*32+((i==1 || i==21) ? final : first)]=1;
    return x;
}
struct Ledger {
    std::vector<double> raw=std::vector<double>(width);
    Output o{raw.data()};
    std::array<uint64_t,4> fp{};
    void run(World& w,int first,int final) {
        const auto x=place(first,final);
        w.step(x.data(),raw.data(),fp.data());
        double cost=0.,ordinary=0.;
        for (int i=0;i<3024;++i) {
            cost+=o.dwell[i];
            ordinary+=o.ordinary[i];
        }
        check(cost,ordinary+o.stats[9],"ordinary plus drain");
        check(o.stats[0],o.stats[1]+o.stats[2],"request conservation");
        check(o.stats[4]+o.stats[3],o.stats[5],"cumulative time conservation");
        for (int r=0;r<136;++r) {
            double occupied=0.;
            for (int i=0;i<22;++i) {
                const int k=i*136+r;
                const int d=r<32 ? i*32+r : 704+i*104+r-32;
                check(o.served[k]+o.queue[k],o.ordinary[d],"per-stage occupancy account");
                demand_true(o.served[k]>=-1.e-8 && o.queue[k]>=-1.e-8,"negative occupancy");
                occupied+=o.served[k];
            }
            demand_true(occupied<=span+1.e-8,"overallocated resource");
        }
    }
    void cpu(int stage,int node,double served,double shared) const {
        const int k=stage*136+node;
        check(o.served[k],served,"CPU service seconds");
        check(o.queue[k],shared,"CPU extra residence");
        check(o.dwell[stage*32+node],served+shared,"CPU total residence");
    }
};

// This oracle uses piecewise elapsed time, not the event calendar or the
// production virtual clock. Only the actual supply times are shared.
double at_end(const Schedule& s,size_t k,double end) {
    return k+1<s.size() ? s[k+1].time : end;
}
double supplied(const Schedule& s,double start,double end) {
    long double work=0.;
    for (size_t k=0;k<s.size();++k) {
        const double dt=at_end(s,k,end)-std::max(start,s[k].time);
        if (dt>0.) work+=static_cast<long double>(dt)*s[k].rate;
    }
    return double(work);
}
double completes(const Schedule& s,double start,double work,double end) {
    for (size_t k=0;k<s.size();++k) {
        const double a=std::max(start,s[k].time), b=at_end(s,k,end);
        if (b<=a) continue;
        if ((b-a)*s[k].rate>=work) return a+work/s[k].rate;
        work-=(b-a)*s[k].rate;
    }
    throw std::logic_error("oracle exhausted supply");
}

uint64_t scramble(uint64_t x) {
    x=(x^(x>>30))*13787848793156543929ULL;
    x=(x^(x>>27))*10723151780598845931ULL;
    return x^(x>>31);
}
int oracle(uint64_t seed,int t,int n,int mode) {
    if (mode<13) return mode;
    const uint64_t counter=uint64_t(t)*11400714819323198485ULL+n;
    const uint64_t r=scramble(counter^scramble(seed+0x173a431b59a1cfddULL));
    return r<(uint64_t(1)<<(mode==15 ? 61 : 62)) ? (mode==13 ? 11 : 12) : 8;
}
// Check every draw against an independent reconstruction of the ABI contract.
// The Python test separately measures collisions and correlations of the keys.
void check_draws() {
    for(int mode:{13,14,15}) {
        int draws=0,variable=0;
        for(int base:{187000,187800}) for(int seed=base;seed<base+128;++seed)
            for(int t=0;t<168;++t) for(int n=0;n<32;++n) {
                const int actual=edge187::contract(seed,t,n,mode);
                demand_true(actual==oracle(seed,t,n,mode),"contract mismatch on full panel");
                variable+=actual!=8;
                ++draws;
            }
        std::cout<<"{\"panel_mode\":"<<mode<<",\"draws\":"<<draws
                 <<",\"variable\":"<<variable<<"}\n";
    }
}
void verify_contract(World& w,uint64_t seed,int t,int mode) {
    double code[32]{};
    demand_true(edge187_contract(&w,code)==0,"contract ABI");
    for(int n=0;n<32;++n) {
        int c=oracle(seed,t,n,mode);
        check(code[n],c==8 ? 0. : c==10 ? 2. : c==11 ? 10. : 30.,"observable contract",0.);
    }
}
void check_profiles() {
    for (int mode:{8,10,11,12,13,14,15}) {
        int profiles=0,variable=0;
        uint64_t segments=0,low_segments=0;
        double worst=0.,low_seconds=0.;
        for (uint64_t seed:{187101ULL,187102ULL}) for (int t:{0,1,17,167})
            for (int n=0;n<32;++n) {
                const int m=model::CPU[n]==18 ? 8 : 12;
                const double base=m==8 ? 2.10 : 1.90;
                const double avg=change181::cpu(seed,t,n,base)*m;
                const double begin=t*span,end=begin+span;
                const auto s=edge187::schedule(seed,t,n,m,avg,mode);
                const int active=oracle(seed,t,n,mode);
                variable+=active!=8;
                demand_true(edge187::contract(seed,t,n,mode)==active,"wrong contract type");
                const auto same=edge187::schedule(seed,t,n,m,avg,active);
                demand_true(!s.empty() && s.size()==same.size() && s.front().time==begin,
                            "missing start point or nondeterministic profile");
                if (active==8) demand_true(s.size()==1 && s[0].rate==avg,"constant mode changed");
                double busy=0.;
                int intervals=0;
                for (size_t k=0;k<s.size();++k) {
                    const auto& x=s[k];
                    demand_true(x.node==n && x.time==same[k].time && x.rate==same[k].rate,
                                "profile mismatch");
                    const double dt=at_end(s,k,end)-x.time;
                    demand_true(dt>0. && x.time>=begin && x.time<end && std::isfinite(x.rate),
                                "invalid segment");
                    if (active!=8) {
                        demand_true(std::abs(x.rate-base)<1.e-12 || std::abs(x.rate-m*base)<1.e-12,
                                    "unexpected effective capacity");
                        if (std::abs(x.rate-base)<1.e-12) {
                            busy+=dt;
                            ++intervals;
                        }
                    }
                }
                const double err=std::abs(supplied(s,begin,end)-avg*span);
                worst=std::max(worst,err);
                demand_true(err<=1.e-9*avg*span,"integrated CPU supply changed");
                if (active!=8) {
                    demand_true(std::abs(busy-span*(m*base-avg)/((m-1)*base))<1.e-5,
                                "wrong occupied interval");
                    // Rotation can split the first low interval around the seam.
                    if (s.front().rate==base && s.back().rate==base) --intervals;
                    const double target=active==10 ? 2. : active==11 ? 10. : 30.;
                    demand_true(intervals==std::max(1,int(std::round(busy/target))),
                                "wrong occupied interval count");
                }
                low_segments+=intervals;
                low_seconds+=busy;
                segments+=s.size();
                ++profiles;
            }
        std::cout<<"{\"mode\":"<<mode<<",\"profiles\":"<<profiles<<",\"segments\":"<<segments
                 <<",\"variable\":"<<variable<<",\"low_segments\":"<<low_segments<<",\"mean_low_seconds\":"
                 <<(low_segments ? low_seconds/low_segments : 0.)
                 <<",\"max_integral_error_Gcycles\":"<<worst<<"}\n";
    }
}

void hand_cases() {
    const auto a=place(31,30);
    for (int test:{1,2,3}) {
        auto w=std::make_unique<World>(187000+test,table.data(),8,1);
        Matrix x(a.data(),w->tape->layout);
        Ledger y;
        auto& o=y.o;
        w->enter_frame();
        auto until=[&](double end){w->run_until(end,true,x,o);};
        auto admit=[&](uint64_t id,int ap,int s) {w->admit({w->now,id,ap,s,460+int(id)},o);};
        if (test==1) {
            // Equal radio sharing puts two jobs on CPU 31 at t=2. Actual
            // work 4 and 8+w0 gives a 2:1 rate ratio. At the speed change
            // 2 and 1 units have run. Residual work must not reset weights.
            admit(0,31,0); admit(1,31,7);
            until(2.375);
            w->resize(31,2.375,4.,o);
            check(w->resources[31].sum.work,9.+.0663552,"work on first speed change");
            until(3.126);
            check(o.completed[31],1.,"short job completion");
            check(o.completed[20*32+31],0.,"long job still active");
            until(4.7);
            y.cpu(0,31,.75,.375);
            y.cpu(20,31,1.875+.0663552/4.,.75);
            check(o.dwell[2992+31],4.,"equal wireless shares");
        } else if (test==2) {
            // Two identical jobs arrive at the same CPU at 2 and 2.5 s.
            // At 2.75 the total rate halves. A and B still share 1:1
            // until A completes at 4.25, then B finishes at 5.25.
            admit(0,0,0);
            until(.5); admit(1,1,7);
            until(2.75); w->resize(31,2.75,4.,o);
            check(w->resources[31].sum.work,10.,"work with staggered arrivals");
            until(5.5);
            y.cpu(0,31,1.375,.875);
            y.cpu(20,31,1.875,.875);
            check(o.served[32],1.,"first wire unaffected");
            check(o.served[20*136+34],1.,"second wire unaffected");
        } else {
            // Complete all due events, then change the rate, then admit
            // the next request at that timestamp. No CPU time is invented.
            admit(0,31,0); admit(1,31,7);
            until(3.); w->resize(31,3.,4.,o);
            until(5.);
            check(o.completed[31],1.,"simultaneous completion A");
            check(o.completed[20*32+31],1.,"simultaneous completion B");
            w->resize(31,5.,16.,o);
            admit(2,31,0);
            until(6.75);
            check(o.completed[31],2.,"arrival after speed change");
            y.cpu(0,31,2.,1.5);
            y.cpu(20,31,1.5,1.5);
        }
    }
}

void handoff() {
    for (int mode:{8,11,13,14,15}) {
        const uint64_t seed=mode>=13 ? 187039 : 187004;
        auto w=std::make_unique<World>(seed,table.data(),mode,2);
        Ledger y0,y1,twin;
        verify_contract(*w,seed,0,mode);
        if (mode>=13)
            demand_true(oracle(seed,0,31,mode)==8 && oracle(seed,1,31,mode)!=8 &&
                        oracle(seed,1,29,mode)==8,"missing steady-variable transition");
        y0.run(*w,31,30);
        verify_contract(*w,seed,1,mode);
        check(y0.o.stats[2],1.,"carried population");
        check(y0.o.stats[3],11.,"age at physical boundary");
        y0.cpu(0,31,10.,0.);
        const double work=1000.-supplied(edge187::schedule(seed,0,31,8,8.,mode),7190.,7200.);
        check(w->resources[31].sum.work,work,"old frame service");
        constexpr size_t carry=32*3+32+22*8+16+22+32+704+104*3+32*32*104;
        std::vector<double> state(carry+22*136*4);
        w->state(state.data());
        check(state[31*3],16.,"next frame nominal pool rate");
        check(state[carry+31*4],1.,"live count");
        check(state[carry+31*4+1],work/16.,"remaining seconds at next budget");
        const double finish0=completes(edge187::schedule(seed,1,31,8,16.,mode),7200.,work,14400.);
        const double finish1=completes(edge187::schedule(seed,1,29,8,16.,mode),finish0+.25,10.,14400.);
        std::unique_ptr<World> fork(static_cast<World*>(edge187_fork(w.get(),2)));
        demand_true(bool(fork),"fork failed");
        verify_contract(*fork,seed,1,mode);
        y1.run(*w,29,29);
        twin.run(*fork,29,29);
        demand_true(y1.fp==twin.fp && y1.raw==twin.raw && w->histogram==fork->histogram,
                    "different result after fork");
        for (int n=0;n<32;++n) {
            check(w->energy[n],16.*span,"supply ledger",1.e-6);
            int profile=oracle(seed,1,n,mode);
            check(w->busy[n],profile==8 ? 0. : span*(16.8-16.)/(16.8-2.1),"busy ledger",1.e-6);
            check(w->changes[n],edge187::schedule(seed,1,n,8,16.,profile).size()-1,"change ledger");
            check(fork->energy[n],w->energy[n],"fork energy",0.);
            check(fork->busy[n],w->busy[n],"fork busy",0.);
            check(fork->changes[n],w->changes[n],"fork changes",0.);
        }
        check(y1.o.completed[31],1.,"carried computation was moved");
        check(y1.o.od[(32+31)*32+29],1.,"new deployment ignored");
        check(y1.o.served[136+32+59],.25,"handoff transmission");
        y1.cpu(0,31,finish0-7200.,0.);
        y1.cpu(1,29,finish1-finish0-.25,0.);
        check(y1.o.stats[4],finish1-7189.,"handoff completion");
        check(y1.o.stats[5],finish1-7189.,"handoff residence");
        std::cout<<"{\"handoff_mode\":"<<mode<<",\"delay_s\":"<<y1.o.stats[4]
                 <<",\"expected_s\":"<<finish1-7189.<<",\"remaining_Gcycles\":"<<work<<"}\n";
    }
}

void drain(int mode) {
    // Cross two boundaries. The last stage is local, so its 8 Gcycles
    // follow the first stage immediately, without extra transfer.
    const uint64_t seed=mode>=13 ? 187012 : 187005;
    const int profile=oracle(seed,0,31,mode);
    if (mode>=13)
        demand_true(profile!=8 && oracle(seed,2,31,mode)==8,"uninformative drain contrast");
    auto w=std::make_unique<World>(seed,table.data(),mode,1);
    Ledger y;
    y.run(*w,31,31);
    const double first=supplied(edge187::schedule(seed,0,31,8,8.,mode),7199.,7200.);
    const double remaining=60000.+8.-first-8.*span;
    const double finish=completes(edge187::schedule(seed,2,31,8,8.,profile),14400.,remaining,21600.);
    const double alternate=completes(edge187::schedule(seed,2,31,8,8.,mode),14400.,remaining,21600.);
    if (mode>=13) demand_true(std::abs(finish-alternate)>1.e-6,"tail test cannot distinguish resampling");
    check(y.o.stats[8],1.,"pre-drain pending");
    check(y.o.stats[2],0.,"post-drain pending");
    check(y.o.stats[1],1.,"single completion");
    check(y.o.stats[4],finish-7198.,"whole delay",2.e-7);
    check(y.o.stats[6],finish,"time of final completion",2.e-7);
    check(y.o.stats[9],finish-7200.,"drain only",2.e-7);
    check(y.o.served[31],1.,"tail entered ordinary service");
    check(y.o.ordinary[31],1.,"tail entered ordinary residence");
    check(w->energy[31],8.*span,"tail overwrote ordinary supply",1.e-6);
    std::cout<<"{\"tail_mode\":"<<mode<<",\"redraw_contract_s\":"<<alternate<<",\"end_s\":"<<y.o.stats[6]
             <<",\"expected_s\":"<<finish<<",\"tail_s\":"<<y.o.stats[9]<<"}\n";
}
} // namespace

int main() {
    try {
        std::cout<<std::setprecision(17);
        table.fill(1.);
        check_profiles();
        hand_cases();
        handoff();
        for (int mode:{11,13,14,15}) drain(mode);
        check_draws();
        std::cout<<"{\"passed\":true,\"max_ledger_error\":"<<max_error<<"}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
