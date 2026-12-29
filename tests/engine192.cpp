// REBUILD192 independent network tests. No policy, deployment or run files read.
#include "../simulation/edge192/engine.cpp"
#include <iostream>
#include <iomanip>
#include <numeric>

namespace {
constexpr int N = 3, E = 4, R = N + E + A, AP0 = N + E;
using Matrix = std::array<uint8_t, M*N>;
using Rates = std::array<double, R>;

void near(double got, long double wanted, const char* what, double tol = 1e-9) {
    if (!(std::abs(got - wanted) <= tol)) {
        std::cerr << std::setprecision(17) << what << " got " << got
                  << " expected " << double(wanted) << '\n';
        throw std::runtime_error(what);
    }
}

template<class F> void rejects(F fn, const char* fragment) {
    try { fn(); }
    catch (const std::runtime_error& e) {
        if (std::strstr(e.what(), fragment)) return;
        throw;
    }
    throw std::runtime_error("invalid world event accepted");
}

struct Chain {
    // Directed edges 0->1, 1->0, 1->2, 2->1. All APs enter at node 0.
    int next[N*N] = {-1,0,0, 1,-1,2, 3,3,-1}, dst[E] = {1,0,2,1}, ap[A]{};
    std::array<int, M+N> mem, disk;
    std::array<double, M*N> cpu;
    std::array<double, M+B> mb;
    Matrix x{};
    Chain() {
        mem.fill(1); disk.fill(1); cpu.fill(1.); mb.fill(1.);
        for (int i=0; i<N; ++i) mem[M+i] = disk[M+i] = M;
        for (int i=0; i<M; ++i) x[i*N+2] = 1;
    }
    World world(u64 stream=192045, u64 policy=192046) const {
        return World(N,E,stream,policy,next,dst,ap,mem.data(),disk.data(),cpu.data(),mb.data());
    }
    void place(int stage, int node) {
        for (int j=0;j<N;++j) x[stage*N+j] = (j==node);
    }
    void workloads() {
        place(1,1); place(3,1); place(4,0);
        mb[0]=2; mb[1]=3; mb[M]=5; cpu[2]=7; cpu[N+1]=11;
        mb[2]=2; mb[3]=3; mb[4]=4; mb[M+1]=1;
        cpu[2*N+2]=4; cpu[3*N+1]=6; cpu[4*N]=8;
    }
};

struct Record {
    vector<double> m, stats, pairs, load;
    vector<u64> hist;
    vector<int> history;
    vector<uint8_t> pinned;
    u64 digest = 0;
    explicit Record(int windows) : m(windows*MET), stats(R*8), pairs(M*N*4),
        load(2*R), hist(H), history(windows*K), pinned(M*N) {}
    // For deterministic arrivals at time zero only. Production World's
    // arrival generator is exercised separately in replay().
    void setup(World& w, const Matrix& x, const Rates& rates) {
        w.install(x.data()); w.m=m.data(); w.resources=stats.data(); w.pairs=pairs.data();
        w.hist=hist.data();
        for(int z=0;z<R;++z) w.q[z].set(0,rates[z]);
    }
    void run(World& w, const Matrix& x, const double* cdf, const double* rates,
             int count, bool end, const double* net=nullptr) {
        const int offset = w.frame;
        check((offset+count)*MET <= int(m.size()),"record too small");
        w.run(x.data(),cdf,rates,count,end,m.data()+offset*MET,stats.data(),pairs.data(),
              hist.data(),history.data()+offset*K,pinned.data(),load.data(),&digest,net);
    }
    void settled(const World& w) const {
        check(w.terminal && w.arrived==w.finished && w.active==0 &&
              w.cal.top()==-1 && w.cal.next()==inf,"drain");
        check(std::accumulate(hist.begin(),hist.end(),u64(0))==w.arrived,"completion histogram");
        for (auto b:pinned) check(!b,"image still pinned");
        for (auto d:load) check(d==0,"work remaining");
        long double elapsed=0, finished=0, service=0, count=0;
        for(int f=0; f<w.frame; ++f) {
            const auto a=m.data()+MET*f;
            count+=a[0]; elapsed+=a[3]; finished+=a[2]; service+=a[8]+a[9]+a[10];
        }
        const double tol = 1e-10*(1+w.delay.value);
        check(count==w.arrived,"missing arrivals");
        near(w.delay.value,elapsed,"elapsed area",tol);
        near(w.delay.value,finished,"finished request duration",tol);
        near(w.delay.value,service,"resource residence",tol);
        for(int z=0;z<R;++z) check(stats[z*8]==stats[z*8+5],"open resource");
    }
};

double scale(const World& w, u64 key=0) { return .5+uniform(w.source^mix(877+key)); }

void hand() {
    Chain c; c.workloads();
    auto w=c.world();
    Record rec(1);
    Rates speed; speed.fill(scale(w));
    rec.setup(w,c.x,speed);
    w.admit(0);
    // Upload, two forward hops, stage 0, backward hop, stage 1,
    // final result delivered via the AP and then its radio.
    const int z[]={AP0,3,5,2,6,1,4,AP0};
    const double end[]={2,4,6,13,16,27,32,37};
    for(int i=0;i<8;++i) {
        check(w.cal.top()==z[i],"single-request route");
        near(w.cal.next(),end[i],"single-request service time");
        w.complete();
    }
    check(w.finished==1 && w.cal.top()==-1,"single-request completion");
    near(rec.m[8],18,"CPU"); near(rec.m[9],12,"wire"); near(rec.m[10],7,"radio");
    near(rec.m[2],37,"latency"); near(rec.m[3],37,"integral");
    for(int i=11;i<17;++i) near(rec.m[i],0,"spurious contention");
}

void boundaries() {
    std::array<double,K> empty{};
    // The old matrix has a single copy at node 0, whose budget is one.
    Chain c; c.place(0,0); c.mem[M]=1;
    c.mb[0]=512; c.cpu[0]=388;
    auto w=c.world();
    Rates speed; speed.fill(scale(w));
    Record rec(2); rec.setup(w,c.x,speed);
    w.admit(0);
    rec.run(w,c.x,empty.data(),speed.data(),1,false);
    check(w.cal.next()==900 && rec.pinned[0] && rec.load[0]==1 &&
          rec.load[1]==0 && rec.m[4]==1,"left limit at deployment");
    near(rec.m[3],900,"first frame integral"); near(rec.m[2],0,"unfinished at boundary");
    auto old=c.x;
    c.place(0,2); c.place(1,0);
    auto probe=w;  // Rejecting the swap should not affect the continuing world.
    rejects([&]{probe.install(c.x.data());},"draining");
    probe.install(old.data()); // A retained image must not be charged twice.
    c.place(1,1);
    rec.run(w,c.x,empty.data(),speed.data(),1,true);
    check(rec.pairs[4*(N+1)]==1 && rec.pairs[4*(N+2)]==0,
          "same-time completion must use new deployment for next stage");
    near(rec.m[MET+3],4,"second frame integral");
    near(rec.m[MET+2],904,"completion includes entire life");
    rec.settled(w);

    // Stage 0 target is already pinned while its input traverses a link.
    Chain h; h.place(0,1); h.disk[M+1]=1;
    auto v=h.world();
    speed.fill(scale(v)); speed[3]/=1800;
    Record rec2(2); rec2.setup(v,h.x,speed);
    v.admit(0);
    rec2.run(v,h.x,empty.data(),speed.data(),1,false);
    check(rec2.pinned[1] && rec2.load[6]==1 && rec2.load[2]==0,"in-flight image");
    near(rec2.load[7],scale(v)*901./1800,"in-flight work");
    h.place(0,0); h.place(1,1);
    auto disk_probe=v;
    rejects([&]{disk_probe.install(h.x.data());},"draining");
    h.place(1,0); speed[3]*=2;
    rec2.run(v,h.x,empty.data(),speed.data(),1,true);
    check(rec2.stats[8]==1 && rec2.stats[0]==1 && rec2.pairs[4*N]==1,
          "prior destination changed in flight");
    near(rec2.m[MET+2],1354.5,"speed change preserves previous service");
    rec2.settled(v);
}

// A separate event integrator. All requests start at t=0. No heap, virtual
// time, route lookup, shared clock counters or production job scheduling.
struct Hop { int z; double work; };
struct Traveller {
    int business;
    vector<Hop> hops;
    double factor;
    size_t i=0;
    long double left=0, arrival=0, overlap=0, mixed=0;
    bool live() const { return i<hops.size(); }
    int resource() const { return hops[i].z; }
};

double independent() {
    Chain c; c.workloads();
    auto w=c.world();
    Rates speed;
    for(int z=0;z<R;++z) speed[z]=1.+.1*z;
    Record rec(1); rec.setup(w,c.x,speed);
    vector<Traveller> v;
    // AP2 has same-business arrivals only. AP0 and AP1 have mixtures.
    for(int mark : {0,0,1,8,9,8,16,16}) {
        const int a=AP0+mark/B;
        vector<Hop> path;
        if(mark%B==0) path={{a,2},{3,2},{5,2},{2,7},{6,3},{1,11},{4,5},{a,5}};
        else path={{a,2},{3,2},{5,2},{2,4},{6,3},{1,6},{4,4},{0,8},{a,1}};
        const double s=scale(w,v.size());
        v.push_back({mark%B,path,s,0,s*2});
        w.admit(mark);
    }
    int left=int(v.size());
    long double now=0, error_max=0, life=0, area=0;
    std::array<long double,8*R> expected{};
    while(left) {
        std::array<int,R> count{};
        for(const auto& t:v) if(t.live()) ++count[t.resource()];
        long double dt=inf;
        int winner=-1;
        for(int j=0;j<int(v.size());++j) if(v[j].live()) {
            int z=v[j].resource();
            long double d=v[j].left*count[z]/speed[z];
            if(d<dt) {dt=d;winner=j;}
        }
        check(winner>=0 && dt>=0,"reference event");
        for(auto& t:v) if(t.live()) {
            int z=t.resource();
            t.left-=dt*speed[z]/count[z];
            if(count[z]>1) t.overlap+=dt;
            for(const auto& y:v) if(y.live() && y.resource()==z && t.business!=y.business) {
                t.mixed+=dt;
                break;
            }
        }
        area+=dt*left;
        now+=dt;
        auto& t=v[winner];
        const int z=t.resource();
        check(w.cal.top()==z,"resource differs from independent event");
        error_max=std::max(error_max,std::abs(w.cal.next()-now));
        near(w.cal.next(),now,"network event time");
        auto b=expected.data()+8*z;
        b[0]++; b[1]+=t.factor*t.hops[t.i].work; b[2]+=now-t.arrival;
        b[3]+=t.overlap; b[4]+=t.mixed; b[5]++; b[6]+=(t.overlap>0); b[7]+=(t.mixed>0);
        ++t.i; t.arrival=now; t.overlap=t.mixed=0;
        if(t.live()) t.left=t.factor*t.hops[t.i].work;
        else { --left; life+=now; }
        w.complete();
    }
    for(int i=0;i<R*8;++i) near(rec.stats[i],expected[i],"per-resource contention");
    near(rec.m[2],life,"direct latency"); near(rec.m[3],area,"direct area");
    check(w.finished==v.size() && w.active==0,"reference drain");
    check(rec.m[14]>0,"missing cross-business CPU contention");
    check(rec.m[15]>0,"missing cross-business link contention");
    check(rec.m[16]>0 && rec.m[13]>rec.m[16],"missing radio contention regimes");
    return double(error_max);
}

int dispatch_streams() {
    Chain c; c.x.fill(1);
    std::array<double,64> zeros{};
    int checked=0;
    for(bool neural:{false,true}) {
        auto w=c.world();
        Rates speed; speed.fill(1);
        Record rec(1); rec.setup(w,c.x,speed);
        if(neural) w.weights=zeros.data();
        // The old symmetric XOR had exact aliases for (123,0)/(124,1)
        // and between request/node pairs (999,0)/(1000,1).
        for(u64 k=123;k<=1001;++k) {
            if(k>144 && k<999) continue;
            for(int i=0;i<M;++i) {
                const int b=int(std::upper_bound(first,first+B+1,i)-first)-1;
                w.jobs.push_back({k,0,0,1,0,b,i,0,-1});
                w.dispatch(int(w.jobs.size())-1);
                const u64 counter=k*M+i;
                int expected=int(N*uniform(w.policy^mix(counter)));
                if(neural) {
                    // Equal logits -> highest uniform wins (Gumbel is monotone).
                    double best=-1;
                    for(int node=0;node<N;++node) {
                        double u=uniform(w.policy^mix(counter*N+node));
                        if(u>best){best=u;expected=node;}
                    }
                }
                check(w.jobs.back().to==expected,"ordered dispatch counter");
                ++checked;
            }
        }
    }
    return checked;
}

void replay() {
    constexpr int frames=8;
    Chain c; c.workloads();
    c.x[0]=1; c.x[2*N+1]=1;
    vector<double> cdf(K*frames), rates(R*frames);
    for(int f=0;f<frames;++f) {
        for(int k=0;k<K;++k)
            cdf[f*K+k]=(f==2?0.:.35)*(k<1?.28:k<8?.5:k<9?.75:1.);
        for(int z=0;z<R;++z) rates[f*R+z]=.7+.15*((f+3*z)%7);
    }
    auto a=c.world(), b=c.world(), d=c.world(192045,300015);
    Record all(frames), part(frames), alt(frames);
    all.run(a,c.x,cdf.data(),rates.data(),frames,true);
    int maximum=0;
    for(int block:{1,2,4,1}) {
        int offset=b.frame;
        part.run(b,c.x,cdf.data()+K*offset,rates.data()+R*offset,block,offset+block==frames);
        maximum=std::max(maximum,b.active);
        if(!b.terminal) {
            int residents=0;
            for(int z=0;z<R;++z) residents+=int(part.load[2*z]);
            check(residents==b.active,"one resource per live request");
        }
    }
    std::array<double,64> net{};
    net[4]=.8; net[7]=.9;
    alt.run(d,c.x,cdf.data(),rates.data(),frames,true,net.data());
    all.settled(a); part.settled(b); alt.settled(d);
    check(a.arrived>1000 && maximum>0 && a.now>F*frames && all.m[(frames-1)*MET+4]>0,
          "real traffic must cross the final boundary");
    check(all.hist==part.hist && all.digest==part.digest && all.history==part.history &&
          all.stats==part.stats && all.pairs==part.pairs,"segmented resource replay");
    check(all.m==part.m,"segmented frame ledger");
    for(int f=0;f<frames-1;++f)
        check(all.m[f*MET+19]==(f+1)*F && all.m[f*MET+23]==all.m[f*MET+4],
              "missing intermediate frame snapshot");
    check(all.history==alt.history && all.digest==alt.digest && a.arrived==d.arrived &&
          all.pairs!=alt.pairs,"external stream must be dispatch independent");
    rejects([&]{a.run(c.x.data(),cdf.data(),rates.data(),1,0,nullptr,nullptr,nullptr,
                      nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);},"finished stream");
    auto bad=c.world();
    Record test(1);
    cdf[2]=0;
    rejects([&]{test.run(bad,c.x,cdf.data(),rates.data(),1,true);},"CDF");
    std::cout << ",\"generated\":" << a.arrived << ",\"pre_drain_active\":"
              << int(all.m[(frames-1)*MET+4]) << ",\"drain_s\":" << a.now-F*frames
              << ",\"latency_sum_s\":" << a.delay.value << ",\"area_s\":" << a.area.value
              << ",\"resource_s\":" << a.stay.value << ",\"dispatch_alt_sum_s\":" << d.delay.value;
}
} // namespace

int main() try {
    hand();
    boundaries();
    auto error_s=independent();
    auto draws=dispatch_streams();
    std::cout << std::setprecision(15) << "{\"manual_s\":37,\"boundary_s\":904,"
              << "\"inflight_s\":1354.5,\"reference_max_event_error_s\":" << error_s
              << ",\"dispatch_checks\":" << draws;
    replay();
    std::cout << ",\"passed\":true}\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr << "engine192 failed: " << e.what() << '\n';
    return 1;
}
