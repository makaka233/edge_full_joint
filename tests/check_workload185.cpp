// Standalone C++17 audit. Build with the production 185 macros but without
// -shared. Optional argv[1] is a row-major 32 x 8 table185() text export.
// Does not instantiate a deployment agent or schedule any requests.
#include "../simulation/edge185/workload.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>

namespace {
using edge184::Arrival;
using edge185::Workload;
using Table=std::array<double,256>;
constexpr int periods=2, readers=4;
constexpr int pixels[]={307200,368640,384000,480000,368640,384000,407040,307200};
constexpr int raw[]={5,5,3,3,3,3,5,5}, dense[]={32,32,24,24,32,32,32,32};
constexpr int cadence[]={8,6,16};
constexpr uint64_t fnv=1099511628211ULL, initial=14695981039346656037ULL;
void require(bool condition,const char* text) {
    if (!condition) throw std::logic_error(text);
}
bool close(double a,double b) {
    return std::abs(a-b)<=2.e-13*std::max({1.,std::abs(a),std::abs(b)});
}
uint64_t bits(double x) {
    uint64_t b;
    std::memcpy(&b,&x,sizeof(b));
    return b;
}

// Independent workload accounting in cells, bytes and equivalent Gcycles.
// Fused PI performs the same preprocessing as a separate P.
int cycles(int s,int i) {
    const int first=model::START[s], end=first+model::LEN[s];
    if (i==end-1) return 768+2*3072;
    if (i==end-2) return 768+3*3072+(i==first ? 720 : 0);
    return 720;
}
double nominal_minimum(const Table& table) {
    double result=1.e9;
    for (int s=0;s<8;++s) {
        for (int i=model::START[s];i<model::START[s]+model::LEN[s];++i) {
            const int family=i==model::START[s] ? (model::LEN[s]==2 ? 1 : 0)
                             : i+1==model::START[s]+model::LEN[s] ? 3 : 2;
            for (int j=0;j<64;++j) {
                double v=(pixels[s]/4)*double(cycles(s,i))/1.e9;
                result=std::min(result,v*table[64*family+j]);
            }
        }
    }
    require(close(result,.0663552) && close(result,edge185::min_stage),"CPU weight reference");
    return result;
}

void same_layout(const edge184::Layout& a,const edge184::Layout& b) {
    for (int n=0;n<32;++n) {
        require(a.workers[n]==b.workers[n] && a.hardware[n]==b.hardware[n] &&
                a.ram[n]==b.ram[n] && a.ssd[n]==b.ssd[n],"node mismatch");
        for (int m=0;m<32;++m) {
            require(a.len[n][m]==b.len[n][m],"route length");
            for (int h=0;h<a.len[n][m];++h)
                require(a.path[n][m][h]==b.path[n][m][h],"route change");
        }
        for (int i=0;i<22;++i)
            require(a.factor[i][n]==b.factor[i][n] && a.kernel[i]==b.kernel[i],"runtime mismatch");
    }
    for (int i=0;i<104;++i)
        require(a.edge[i][0]==b.edge[i][0] && a.edge[i][1]==b.edge[i][1] && a.rate[i]==b.rate[i],
                "network mismatch");
}

struct Catalog {
    uint64_t digest=initial;
    double minimum=1.e9;
    void check(const edge184::Frame& f,const resource30::Frame& profile,
               const edge184::Layout& l,uint64_t seed,int t) {
        for (int n=0;n<32;++n) {
            const double base=l.workers[n]==8 ? 2.10 : 1.90;
            require(close(f.core[n],base*change181::cpu(seed,t,n,1.)),"background CPU changed");
            digest=(digest^bits(f.core[n]))*fnv;
        }
        for (int s=0;s<8;++s) {
            const int points=8*int(std::llround(pixels[s]*profile.alpha[s]/32.));
            require(close(f.alpha[s],4.*points/pixels[s]) && f.beta[s]==profile.beta[s],"source frame");
            const int first=model::START[s], end=first+model::LEN[s];
            for (int i=first;i<end;++i) {
                const int bytes=i==first ? pixels[s]*raw[s] : i==end-1 ? dense[s]*points+64 : 16*points;
                require(close(f.input[i]*125000.,bytes),"payload bytes");
                require(close(f.work[i],double(cycles(s,i))*points*profile.beta[s]/1.e9),"stage work");
                for (int n=0;n<32;++n) minimum=std::min(minimum,f.work[i]*l.factor[i][n]);
                digest=((digest^bits(f.input[i]))*fnv^bits(f.work[i]))*fnv;
            }
        }
    }
};

struct Domain {
    int tick=-1;
    double time=-1.;
};
struct Shift {
    // Independent reconstruction of the twelve trigger offsets; the
    // comparisons below also check group equality without using this RNG.
    double phase[4][3];
    Domain domain[4][3]{};
    explicit Shift(uint64_t seed) {
        std::mt19937_64 random(seed^0x433c0c870176bef5ULL);
        for (auto& row:phase) for (double& u:row)
            u=std::ldexp(double(random()/2048),-53);
    }
    void verify(const Arrival& a,const Arrival& original,int mode) {
        const int k=a.service-5, g=mode==9 ? 0 : a.access/8;
        const int width=cadence[k], tick=int(original.time/width);
        require(a.time>=tick*width && a.time<(tick+1)*width,"device crossed a sampling slot");
        const double predicted=tick*width+phase[g][k]*width;
        require(std::abs(predicted-a.time)<5.e-11,"unexpected trigger phase");
        auto& d=domain[g][k];
        if (tick==d.tick) require(d.time==a.time,"asynchronous within trigger domain");
        else {
            require(tick>d.tick,"trigger order");
            if (d.tick>=0) require(std::abs(a.time-d.time-(tick-d.tick)*width)<5.e-11,"phase drift");
            d={tick,a.time};
        }
    }
};

struct Counts {
    uint64_t humans=0,devices=0,shifted=0,window_moves=0,changed_order=0;
    uint64_t fp=initial, identity=initial;
    size_t batch=0,peak_second=0,peak_rolling=0,peak_100ms=0,peak_ap=0;
    int window_delta=0;
    double max_early=0.,max_late=0.,total_abs=0.;
};

void check_arrivals(const Workload::Batch& actual,const Workload::Batch& ref,
                    int mode,int t,Shift& phases,Counts& c) {
    require(actual.size()==ref.size() && !actual.empty(),"request count");
    const uint64_t first=ref.front().id;
    std::vector<size_t> position(ref.size(),ref.size());
    std::array<int,8*32*8> delta{};
    size_t batch_start=0,second_start=0,rolling_start=0,short_start=0;
    int ap_load[32]{};
    for (size_t j=0;j<actual.size();++j) {
        const auto& a=actual[j];
        require(a.id>=first && a.id-first<ref.size() && position[a.id-first]==ref.size(),"duplicate or unknown ID");
        position[a.id-first]=j;
        const auto& b=ref[a.id-first];
        require(a.id==b.id && a.user==b.user && a.access==b.access && a.service==b.service,
                "identity, emitter, AP or business changed");
        require(a.time>=7200.*t && a.time<7200.*(t+1),"time outside open-arrival interval");
        require(!j || a.time>actual[j-1].time ||
                (a.time==actual[j-1].time && a.id>actual[j-1].id),"unstable release ordering");
        require((a.user<460)==(a.service>=5),"invalid source class");
        if (a.user<460) {
            ++c.devices;
            if (mode!=8) phases.verify(a,b,mode);
        } else ++c.humans;
        if (a.user>=460 || mode==8) require(bits(a.time)==bits(b.time),"asynchronous clock changed");
        c.shifted+=a.time!=b.time;
        c.changed_order+=a.id!=first+j;
        c.max_early=std::max(c.max_early,b.time-a.time);
        c.max_late=std::max(c.max_late,a.time-b.time);
        c.total_abs+=std::abs(a.time-b.time);
        const int wa=int(a.time/900.)-8*t, wb=int(b.time/900.)-8*t;
        c.window_moves+=wa!=wb;
        ++delta[(wa*32+a.access)*8+a.service];
        --delta[(wb*32+b.access)*8+b.service];
        c.fp=((c.fp^bits(a.time))*fnv^uint64_t(a.user*256+a.access*8+a.service))*fnv;
        if (a.time!=actual[batch_start].time) batch_start=j;
        if (int(a.time)!=int(actual[second_start].time)) second_start=j;
        while (a.time-actual[rolling_start].time>=1.) ++rolling_start;
        while (a.time-actual[short_start].time>=.1) ++short_start;
        if (j==batch_start) std::fill_n(ap_load,32,0);
        c.peak_ap=std::max(c.peak_ap,size_t(++ap_load[a.access]));
        c.batch=std::max(c.batch,j-batch_start+1);
        c.peak_second=std::max(c.peak_second,j-second_start+1);
        c.peak_rolling=std::max(c.peak_rolling,j-rolling_start+1);
        c.peak_100ms=std::max(c.peak_100ms,j-short_start+1);
    }
    for (auto k:position) {
        require(k<ref.size(),"missing ID");
        const auto& sorted=actual[k];
        c.identity=((c.identity^sorted.id)*fnv^uint64_t(sorted.user*256+sorted.access*8+sorted.service))*fnv;
    }
    for (auto x:delta) c.window_delta=std::max(c.window_delta,std::abs(x));
    if (mode==8) require(c.shifted==0 && c.changed_order==0,"async differs from base traffic");
    else require(c.shifted>0 && c.changed_order>0,"trigger had no effect");
}

void audit(uint64_t seed,const Table& costs) {
    auto source=std::make_unique<demand::Generator>(seed);
    std::array<Workload::Batch,periods> refs;
    uint64_t next=0;
    for (int t=0;t<periods;++t) {
        refs[t].reserve(1000000);
        for (int j=1;j<=8;++j)
            source->until(t*7200.+900.*j,[&](const demand::Arrival& v) {
                int ap=v.source.access, service=v.service;
                change181::remap(seed,v.time,int(v.source.id),ap,service);
                require(uint64_t(v.id)==next++,"reference IDs not chronological");
                refs[t].push_back({v.time,uint64_t(v.id),ap,service,int(v.source.id)});
            });
    }
    // The actual table is passed by the test runner. The source stream and
    // all resource inputs are independent of the release mode and layout.
    auto base=std::make_unique<edge184::Tape>(seed,costs.data(),7);
    uint64_t catalog_hash=0;
    for (int mode:{8,7,9}) {
        auto work=std::make_unique<Workload>(seed,costs.data(),mode);
        same_layout(work->layout,base->layout);
        resource30::Profile original;
        original.change181_mode=7;
        original.reset(seed);
        Shift phases(seed);
        Catalog catalog;
        for (int t=0;t<periods;++t) {
            if (t) original.advance();
            catalog.check(work->frame(t),original.frames.back(),work->layout,seed,t);
            std::array<Workload::Handle,readers> batches;
            std::array<std::thread,readers> threads;
            for (int j=0;j<readers;++j)
                threads[j]=std::thread([&,j]{batches[j]=work->arrivals(t);});
            for (auto& thread:threads) thread.join();
            for (const auto& batch:batches) require(batch==batches.front(),"fork did not share batch");
            require(batches.front()==work->arrivals(t),"repeated read changed");
            Counts c;
            const auto& a=*batches.front();
            check_arrivals(a,refs[t],mode,t,phases,c);
            require(t==0 || work->arrivals(t-1)->size()==refs[t-1].size(),"lost preceding batch");
            std::cout << "{\"seed\":" << seed << ",\"mode\":" << mode << ",\"period\":" << t
                      << ",\"count\":" << a.size() << ",\"first_id\":" << refs[t].front().id
                      << ",\"last_id\":" << refs[t].back().id
                      << ",\"first_time\":" << a.front().time << ",\"last_time\":" << a.back().time
                      << ",\"humans\":" << c.humans << ",\"devices\":" << c.devices
                      << ",\"changed_time\":" << c.shifted << ",\"changed_order\":" << c.changed_order
                      << ",\"changed_window900\":" << c.window_moves << ",\"max_window_cell_delta\":" << c.window_delta
                      << ",\"max_advance_s\":" << c.max_early << ",\"max_delay_s\":" << c.max_late
                      << ",\"mean_abs_device_shift_s\":" << c.total_abs/c.devices
                      << ",\"mean_per_s\":" << a.size()/7200. << ",\"peak_fixed_s\":" << c.peak_second
                      << ",\"peak_rolling_s\":" << c.peak_rolling << ",\"peak_rolling_100ms\":" << c.peak_100ms
                      << ",\"peak_simultaneous\":" << c.batch << ",\"peak_same_ap_same_time\":" << c.peak_ap
                      << ",\"identity_by_id\":\"" << c.identity << "\",\"arrival_fingerprint\":\"" << c.fp
                      << "\",\"catalog_cumulative\":\"" << catalog.digest << "\",\"minimum_measured_work\":"
                      << catalog.minimum << ",\"readers\":" << readers << "}" << std::endl;
        }
        if (mode==8) catalog_hash=catalog.digest;
        require(catalog_hash==catalog.digest,"release mode changed frames");
    }
}
} // namespace

int main(int argc,char** argv) {
    Table costs;
    costs.fill(1.);
    if (argc>1) {
        std::ifstream input(argv[1]);
        for (double& x:costs) require(bool(input>>x) && x>0. && std::isfinite(x),"invalid operator table");
    }
    const double ref=nominal_minimum(costs);
    std::cout << std::setprecision(17);
    for (uint64_t seed:{185101ULL,185102ULL}) audit(seed,costs);
    std::cout << "{\"nominal_min_stage_gcycles\":" << ref
              << ",\"table_from_file\":" << (argc>1 ? "true" : "false") << ",\"passed\":true}\n";
}
