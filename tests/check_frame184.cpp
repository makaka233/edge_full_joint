// Standalone C++17 interface audit, using the full REBUILD182 build flags
// without -shared. Emits JSON to stdout. No placement or training is run.
#include "../simulation/edge184/frame.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <thread>

namespace {
using namespace edge184;
using Clock=std::chrono::steady_clock;
using Batch=std::vector<Arrival>;
using Handle=std::shared_ptr<const Batch>;

void require(bool pass,const char* what) {
    if (!pass) throw std::runtime_error(what);
}
bool close(double x,double y) {
    return std::abs(x-y) < 2.e-13*std::max({1.,std::abs(x),std::abs(y)});
}
std::array<double,256> table() {
    // Synthetic non-symmetric probe. This is not a benchmark calibration.
    std::array<double,256> result{};
    for (int i=0;i<256;++i) result[i]=(i+1)/256.;
    return result;
}
struct Stats {
    double min_core_share=1., max_core_share=0.;
    int changed_paths=0;
    int rate_count[3]{};
    int by_version[8]{};
    int by_family[4]{};
};

void check_paths(const Layout& l,std::uint64_t seed,Stats& stats) {
    Network181 old;
    old.reset_network181(seed,true);
    for (int e=0;e<104;++e) {
        require(l.edge[e][0]==old.endpoints181[e][0] && l.edge[e][1]==old.endpoints181[e][1],
                "topology changed");
        const double nominal=model::BANDWIDTH[e]/.80;
        const double share=l.rate[e]/nominal;
        const int category=share==.75 ? 0 : share==.85 ? 1 : share==.95 ? 2 : -1;
        require(category>=0 && l.rate[e]==l.rate[e^1],"invalid available rate");
        ++stats.rate_count[category];
    }
    // Independent Dijkstra with floating seconds per Mbit.
    for (int u=0;u<32;++u) {
        bool done[32]{};
        double dist[32];
        std::fill_n(dist,32,std::numeric_limits<double>::infinity());
        dist[u]=0.;
        for (int iter=0;iter<32;++iter) {
            int at=-1;
            for (int j=0;j<32;++j)
                if (!done[j] && (at<0 || dist[j]<dist[at])) at=j;
            require(at>=0 && std::isfinite(dist[at]),"unreachable node");
            done[at]=true;
            for (int e=0;e<104;++e) if (l.edge[e][0]==at) {
                const int j=l.edge[e][1];
                dist[j]=std::min(dist[j],dist[at]+1./l.rate[e]);
            }
        }
        for (int v=0;v<32;++v) {
            int at=u;
            double time=0.;
            bool visited[32]{};
            visited[u]=true;
            const int h=l.len[u][v];
            require(h>=0 && h<32 && ((u==v)==(h==0)),"wrong path length");
            bool changed=h!=old.ROUTE_L[u][v];
            for (int k=0;k<h;++k) {
                const int e=l.path[u][v][k];
                require(e>=0 && e<104 && l.edge[e][0]==at,"discontinuous path");
                at=l.edge[e][1];
                require(!visited[at],"cycle");
                visited[at]=true;
                time+=1./l.rate[e];
                changed=changed || old.ROUTE[u][v][k]!=e;
            }
            require(at==v && close(time,dist[v]),"nonminimal route under new rates");
            stats.changed_paths+=changed;
        }
    }
}

void check_layout(std::uint64_t seed,Stats& stats) {
    auto probe=table();
    Tape tape(seed,probe.data());
    const auto& l=tape.layout;
    check_paths(l,seed,stats);
    Execution183 old;
    old.reset(seed,true);
    // Derive the expected families from the physical catalog independently
    // of the implementation's indexing. One unbiased 3-bit draw per chain.
    constexpr int family[]={1,3, 0,2,3, 0,2,3, 0,2,3, 0,2,3, 0,2,3, 0,2,3, 1,3};
    std::mt19937_64 stream(seed ^ 0x95fda18bb2009306ULL);
    int expected[22]{};
    for (int s=0;s<8;++s) {
        const int version=int(stream() & 7ULL);
        ++stats.by_version[version];
        for (int j=0;j<model::LEN[s];++j) {
            const int k=model::START[s]+j;
            ++stats.by_family[family[k]];
            expected[k]=8*family[k]+version;
            require(l.kernel[k]==expected[k],"kernel family or chain version mismatch");
        }
    }
    resource30::Profile original;
    original.change181_mode=7;
    original.reset(seed);
    for (int n=0;n<32;++n) {
        require(l.hardware[n]==old.hardware[n],"hardware identity");
        require(l.ram[n]==original.ram[n] && l.ssd[n]==original.ssd[n],"placement quota");
        require(l.workers[n]==(model::CPU[n]==18 ? 8 : 12),"worker count");
        for (int k=0;k<22;++k) {
            require(l.factor[k][n]==probe[8*expected[k]+old.hardware[n]],"work multiplier");
        }
    }
    // Query a later resource frame first. The original alpha/beta stream,
    // worker speeds and returned values must be independent of read order.
    auto copy=tape.frame(167);
    copy.input[0]=0.;
    require(copy.input[0]!=tape.frame(167).input[0],"mutable frame alias");
    for (int t=0;t<168;++t) {
        const auto f=tape.frame(t);
        const auto& now=original.frames.back();
        for (int n=0;n<32;++n) {
            const double clock=l.workers[n]==8 ? 2.10 : 1.90;
            const double share=f.core[n]/clock;
            require(share>=.55 && share<=1. && close(share,change181::cpu(seed,t,n,1.)),
                    "nominal frequency or double CPU adjustment");
            stats.min_core_share=std::min(stats.min_core_share,share);
            stats.max_core_share=std::max(stats.max_core_share,share);
        }
        constexpr int points[]={307200,368640,384000,480000,368640,384000,407040,307200};
        for (int s=0;s<8;++s) {
            const auto n=8*std::llround(points[s]*now.alpha[s]/32.);
            require(close(f.alpha[s]*points[s],4.*double(n)) && f.beta[s]==now.beta[s],"integer grid");
            const int k=model::START[s], end=k+model::LEN[s];
            for (int j=k;j<end;++j) {
                const double per_cell=j==k ? (end-k==2 ? 4560. : 720.) : 3840.;
                const double work=per_cell*n*now.beta[s]/1.e9;
                const double head=j==end-1 ? .000512 : 0.;
                const double input=j==k ? model::INPUT[k] : head+(model::INPUT[j]-head)*f.alpha[s]/4.;
                const double bytes=f.input[j]*125000.;
                require(close(input,f.input[j]) && std::abs(bytes-std::round(bytes))<1.e-7,
                        "payload mismatch or partial byte");
                require(close(f.work[j],work),"work budget changed");
            }
        }
        if (t<167) original.advance();
    }
}

void check_tape() {
    constexpr std::uint64_t seed=184071;
    const auto probe=table();
    Tape tape(seed,probe.data());
    demand::Generator original(seed);
    std::uint64_t next=0, digest=14695981039346656037ULL;
    Handle kept;
    std::weak_ptr<const Batch> evicted;
    int moved=0;
    double build=0.;
    for (int t=0;t<4;++t) {
        std::array<Handle,4> reads;
        std::array<std::thread,4> workers;
        const auto start=Clock::now();
        for (int i=0;i<4;++i) workers[i]=std::thread([&,i](){reads[i]=tape.arrivals(t);});
        for (auto& w:workers) w.join();
        build+=std::chrono::duration<double>(Clock::now()-start).count();
        for (const auto& r:reads) require(r==reads.front(),"arrival forks are not shared");
        const auto& arrivals=*reads.front();
        if (t==0) {kept=reads.front(); evicted=kept;}
        if (t==2) {
            require(kept==tape.arrivals(0),"live reader lost older batch");
            kept.reset();
            require(evicted.expired(),"stale tape still owns old events");
            bool refused=false;
            try { (void)tape.arrivals(0); } catch(const std::out_of_range&) { refused=true; }
            require(refused,"silently rewound generator");
        }
        std::size_t index=0;
        // Reference consumes 900s at a time. The implementation uses 7200s.
        // Every source, user, time, type, AP and ID must be identical.
        for (int window=1;window<=8;++window) {
            original.until(t*7200.+window*900.,[&](const demand::Arrival& a) {
                require(index<arrivals.size(),"missing arrival");
                const auto& record=arrivals[index];
                int ap=a.source.access, service=a.service;
                change181::remap(seed,a.time,int(a.source.id),ap,service);
                moved+=ap!=a.source.access;
                require(record.time==a.time && record.user==a.source.id && record.id==next++ &&
                        record.id==std::uint64_t(a.id) && record.access==ap && record.service==service,
                        "request mark or time changed");
                require(record.time>=7200.*t && record.time<7200.*(t+1) &&
                        (!index || record.time>=arrivals[index-1].time),"wrong arrival order or boundary");
                if (a.service>=5)
                    require(record.access==a.source.access && record.service==a.service,"device moved");
                std::uint64_t bits;
                std::memcpy(&bits,&record.time,sizeof(bits));
                digest=(digest^bits)*1099511628211ULL;
                digest=(digest^(std::uint64_t(record.user)*256+ap*8+service))*1099511628211ULL;
                ++index;
            });
        }
        require(index==arrivals.size(),"extra arrival");
    }
    require(moved>0 && next>0,"missing migrating population");
    std::cout << ",\"tape_seed\":" << seed << ",\"periods\":4,\"readers\":4"
              << ",\"events\":" << next << ",\"migrated_events\":" << moved
              << ",\"fingerprint\":\"" << digest << "\",\"generation_s\":" << build
              << ",\"bytes_per_event\":" << sizeof(Arrival);
}
} // namespace

int main() {
    Stats stats;
    for (int n=0;n<8;++n) check_layout(184071+n,stats);
    std::cout << std::setprecision(17)
              << "{\"layouts\":8,\"frames\":" << 8*168 << ",\"paths\":" << 8*32*32
              << ",\"changed_paths\":" << stats.changed_paths << ",\"rate_shares\":["
              << stats.rate_count[0] << ',' << stats.rate_count[1] << ',' << stats.rate_count[2]
              << "],\"min_core_share\":" << stats.min_core_share
              << ",\"max_core_share\":" << stats.max_core_share
              << ",\"family_P_PI_I_V\":[";
    for (int i=0;i<4;++i) std::cout << (i ? "," : "") << stats.by_family[i];
    std::cout << "],\"chain_versions\":[";
    for (int i=0;i<8;++i) std::cout << (i ? "," : "") << stats.by_version[i];
    std::cout << ']';
    check_tape();
    std::cout << ",\"passed\":true}\n";
}
