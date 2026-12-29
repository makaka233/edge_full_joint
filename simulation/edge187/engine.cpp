// REBUILD187. Use the original REBUILD60 generalized processor sharing
// queue and its event calendar. No core leases, FCFS or role for Agent-D
// in the fixed, continuous allocation law.
#if defined(EDGE190)
#include "../edge190/tape.hpp"
#elif !defined(EDGE187_FIXTURE)
#include "../edge185/workload.hpp"
#endif
#include "supply.hpp"
#include <queue>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace edge187 {
namespace {
#ifdef EDGE190
using edge190::Tape;
using edge190::Layout;
using edge190::Frame;
#else
#ifdef EDGE187_FIXTURE
using edge184::Tape;
#else
using Tape=edge185::Workload;
#endif
using edge184::Layout;
using edge184::Frame;
constexpr int N=32, E=104, R=N+E, D=22*R+32;
#endif
using edge184::Arrival;
using namespace std;
constexpr int AP=32, S=22;
int hops(const Layout& l, int a, int b) {
#ifdef EDGE190
    return int(l.path[a][b].size());
#else
    return l.len[a][b];
#endif
}
constexpr int H = (24 + 20 + 1) * 1024 + 2;
constexpr double period_s = 7200., radio_mbps = 300.;
constexpr uint64_t prime = 1099511628211ULL;
static_assert(model::STAGE_COUNT == S && model::SERVICE_COUNT == 8);
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);

uint64_t bits_of(double d) {
    uint64_t b;
    std::memcpy(&b, &d, sizeof(b));
    return b;
}
int bucket(double elapsed) {
    const auto bits = bits_of(elapsed);
    const int power = int((bits >> 52) & 2047) - 1023;
    if (power < -20) return 0;
    if (power > 24) return H - 1;
    return 1 + (power + 20)*1024 + int((bits >> 42) & 1023);
}
uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Sum {
    double value = 0., err = 0.;
    void add(double x) {
        const double y = x - err, t = value + y;
        err = (t - value) - y;
        value = t;
    }
};
struct Output {
    double *stats, *dwell, *ordinary, *served, *od, *completed, *windows, *queue;
#ifndef EDGE190
    explicit Output(double* out):Output(out,N,R,D) {}
#endif
    Output(double* out, int N, int R, int D) : stats(out), dwell(out+10), ordinary(dwell+D),
        served(ordinary+D), od(served+S*R), completed(od+S*N*N),
        windows(completed+S*N), queue(windows+8*AP*8) {
        std::fill(out,queue+S*R,0.);
    }
};
struct Matrix {
    int num[S]{};
#ifdef EDGE190
    vector<vector<int>> ids;
    Matrix(const uint8_t* x, const Layout& l):ids(S,vector<int>(l.n)) {
        const int N=l.n;
        vector<double> ram(N),ssd(N);
#else
    int ids[S][N];
    Matrix(const uint8_t* x, const Layout& l) {
        double ram[N]{}, ssd[N]{};
#endif
        for (int i=0;i<S;++i) {
            for (int n=0;n<N;++n) {
                const auto bit=x[i*N+n];
                if (bit>1) throw std::invalid_argument("non-binary deployment");
                if (!bit) continue;
                ram[n]+=model::STAGE_RAM[i];
                ssd[n]+=model::STAGE_SSD[i];
                if (ram[n]>l.ram[n] || ssd[n]>l.ssd[n])
                    throw std::invalid_argument("deployment exceeds RAM or SSD");
                ids[i][num[i]++]=n;
            }
            if (!num[i]) throw std::invalid_argument("uncovered stage");
        }
    }
    int sample(uint64_t key, int i) const {
        // Same unbiased, stateless choice as the neutral 183 scheduler.
        const uint64_t n=num[i];
        key=mix64(key ^ uint64_t(i));
        uint64_t draw;
        do { draw=mix64(key++); } while (draw<(uint64_t(0)-n)%n);
        return ids[i][draw%n];
    }
};
// P's smallest nominal workload in this catalog is 768x480 /4 *720.
constexpr double reference_work=768.*480./4*720./1.e9;
#ifndef EDGE187_FIXTURE
static_assert(reference_work==edge185::min_stage);
#endif
struct Job {
    double birth, unpaid, remaining, weight, tag;
    uint64_t id,key;
    int frame,access,stage,stop,src,dst,hop;
};
struct Event {
    double time;
    uint64_t serial;
    int type,idx;
};
struct Later {
    bool operator()(const Event& a,const Event& b) const {
        return a.time>b.time || (a.time==b.time && a.serial>b.serial);
    }
};
#include "../native/virtual_queue.hpp"

struct Pool: gps::Queue {
    double capacity=0., last=0.;
    void settle(double now) {
        if(now<last) throw runtime_error("time reversal");
        if(!jobs.empty()) sum.advance((now-last)*capacity);
        last=now;
    }
};

struct World {
    std::shared_ptr<Tape> tape;
    uint64_t route_key, background_key;
    int supply_mode;
#ifdef EDGE190
    const int N=tape->layout.n, E=tape->layout.edges, R=N+E, D=S*R+AP;
    vector<double> energy=vector<double>(N), busy=vector<double>(N), changes=vector<double>(N);
#else
    double energy[N]{}, busy[N]{}, changes[N]{};
#endif
    int nodes() const { return N; }
    int horizon, t=0;
    double now=0.;
    std::vector<Frame> frames; // only periods already entered
#ifdef EDGE190
    demand::Generator cursor{background_key};
    gps::Calendar cal{size_t(R+AP)};
    vector<Pool> resources=vector<Pool>(R+AP);
#else
    gps::Calendar cal;
    Pool resources[R+AP];
#endif
    vector<Job> completed;
    uint64_t serial=0;
    std::array<uint64_t,H> histogram{};
    uint64_t fingerprint=14695981039346656037ULL, arrivals=0, decisions=0, finished=0;
    Sum area, delay;
    World(uint64_t seed, const double* table, int mode, int periods)
#ifdef EDGE190
        : tape(std::make_shared<Tape>(seed,table)),
          route_key(mix64(seed ^ 0x9f6adc1745b131aaULL)), background_key(seed), supply_mode(14), horizon(periods) {

#else
        : tape(std::make_shared<Tape>(seed,table,8)),
          route_key(mix64(seed ^ 0x9f6adc1745b131aaULL)), background_key(seed), supply_mode(mode), horizon(periods) {
        if (mode!=8 && mode!=10 && mode!=11 && (mode<12 || mode>15)) throw runtime_error("unsupported physics");
#endif
        const auto& l=tape->layout;
        for(int i=0;i<E;++i) resources[N+i].capacity=l.rate[i];
        for(int i=0;i<AP;++i) resources[R+i].capacity=radio_mbps;
        for (int n=0;n<N;++n) {
            if (l.workers[n]<1 || l.workers[n]>12) throw std::runtime_error("worker count");
            for (int i=0;i<S;++i)
                if (!(l.factor[i][n]>0. && std::isfinite(l.factor[i][n])))
                    throw std::runtime_error("execution factor");
        }
        for (double x:l.rate)
            if (!(x>0. && std::isfinite(x))) throw std::runtime_error("link rate");
        for (int a=0;a<N;++a) for (int b=0;b<N;++b) {
            int v=a;
            if (hops(l,a,b)<0 || hops(l,a,b)>N) throw std::runtime_error("route length");
            for (int h=0;h<hops(l,a,b);++h) {
                const int e=l.path[a][b][h];
                if (e<0 || e>=E || l.edge[e][0]!=v) throw std::runtime_error("broken route");
                v=l.edge[e][1];
            }
            if (v!=b) throw std::runtime_error("route destination");
        }
    }
    void refresh(int i) {
        auto& r=resources[i];
        if(r.jobs.empty()) {
            cal.cancel(i);
            return;
        }
        if(!(r.sum.weights>0.)) throw runtime_error("negative weight");
        double time=now+max(1.e-10,r.next(r.capacity));
        if(time<=now) time=nextafter(now,numeric_limits<double>::infinity());
        cal.push({time,++serial,0,i});
    }
    double link_rate(int e) const {
        const double nominal=tape->layout.rate[e];
#ifdef EDGE190
        return edge190::available(background_key,t,e,nominal);
#else
        return nominal;
#endif
    }
    void enter_frame() {
#ifdef EDGE190
        // At a deployment boundary, each existing job has already been
        // charged at the previous rate. Keep its route and residual work.
        for(int e=0;e<E;++e) {
            auto& r=resources[N+e];
            r.settle(now);
            r.capacity=link_rate(e);
            if(!(r.capacity>0. && isfinite(r.capacity))) throw runtime_error("link capacity");
            if(!r.jobs.empty()) refresh(N+e);
        }
#endif
        auto f=tape->frame(t);
        for(int i=0;i<N;++i) {
            Pool& r=resources[i];
            r.settle(now);
            r.capacity=f.core[i]*tape->layout.workers[i];
            if(!(r.capacity>0. && isfinite(r.capacity))) throw runtime_error("cpu capacity");
            if(!r.jobs.empty()) refresh(i);
        }
        frames.push_back(f);
    }
    void join(int i,Job& q,double work) {
        Pool& r=resources[i];
        r.settle(now);
        q.remaining=work;
        q.unpaid=now;
        const double weight=i<N ? reference_work/(reference_work+work)
                               : i<R ? 1./sqrt(work) : 1.;
        r.join(q,weight);
        refresh(i);
    }
    void transmit(Job& q) {
        const auto& l=tape->layout;
        const auto& f=frames[q.frame];
        if (q.hop<hops(l,q.src,q.dst)) {
            const int edge=l.path[q.src][q.dst][q.hop++];
            join(N+edge,q,f.input[q.stage]);
        } else {
            join(q.dst,q,f.work[q.stage]*l.factor[q.stage][q.dst]);
        }
    }
    void dispatch(Job& q,const Matrix& x,Output& o,bool tail) {
        q.dst=x.sample(q.key,q.stage);
        ++decisions;
        if(!tail) ++o.od[(q.stage*N+q.src)*N+q.dst];
        q.hop=0;
        transmit(q);
    }
    void admit(const Arrival& a, Output& o) {
        const int s=a.service;
        const int bin=int((a.time-period_s*t)/900.);
        if (unsigned(a.access)>=AP || unsigned(s)>=8 ||
            unsigned(bin)>=8 || a.time<now || !std::isfinite(a.time))
            throw std::runtime_error("external stream ordering, time or identity");
        ++o.windows[(bin*AP+a.access)*8+s];
        ++arrivals;
        fingerprint=(fingerprint^bits_of(a.time))*prime;
        fingerprint=(fingerprint^(uint64_t(a.user)*256+a.access*8+s))*prime;
        now=a.time;
        Job q{};
        q.id=a.id;
        q.birth=now;
        q.key=mix64(route_key ^ a.id);
        q.frame=t;
        q.stage=model::START[s];
        q.stop=q.stage+model::LEN[s];
        q.access=a.access;
#ifdef EDGE190
        q.src=tape->layout.ingress[a.access];
#else
        q.src=a.access;
#endif
        join(R+a.access,q,frames.back().input[q.stage]);
    }
    void account(int i,Job& q,double left,Output& o,bool tail) {
        const double dt=now-q.unpaid;
        if(!(dt>=0.)) throw runtime_error("negative residence");
        if(i>=R) o.dwell[S*R+q.access]+=dt;
        else {
            const int k=q.stage*R+i;
            o.dwell[i<N ? q.stage*N+i : S*N+q.stage*E+i-N]+=dt;
            if(!tail) {
                // The allocator remains fluid. 'queue' is time lost to
                // sharing, not an added delay and not an FCFS wait.
                double service=(q.remaining-left)/resources[i].capacity;
                if(service>dt+1.e-7 || service< -1.e-7) throw runtime_error("occupancy imbalance");
                service=clamp(service,0.,dt);
                o.queue[k]+=dt-service;
                o.served[k]+=service;
            }
        }
        q.unpaid=now;
        q.remaining=left;
    }
    void advance(const Matrix& x,Output& o,bool tail) {
        const auto event=cal.top();
        if(!(event.time>=now && isfinite(event.time))) throw runtime_error("event");
        now=event.time;
        const int i=event.idx;
        cal.pop();
        Pool& r=resources[i];
        r.settle(now);
        completed.clear();
        r.take_due(r.capacity,completed);
        if(completed.empty()) throw runtime_error("empty event");
        for(auto& q:completed) {
            r.sum.adjust(-q.weight,-q.weight*(q.tag-r.sum.clock));
            account(i,q,0.,o,tail);
        }
        if(r.jobs.empty()){
            if(abs(r.sum.work)>1.e-5 || abs(r.sum.weights)>1.e-7)
                throw runtime_error("GPS empty queue imbalance");
            r.sum={};
        }
        refresh(i);
        for(auto& q:completed) {
            if(i>=R) dispatch(q,x,o,tail);
            else if(i>=N) transmit(q);
            else {
                if(!tail) ++o.completed[q.stage*N+i];
                q.src=i;
                if(++q.stage<q.stop) dispatch(q,x,o,tail);
                else {
                    const double elapsed=now-q.birth;
                    ++histogram[bucket(elapsed)];
                    ++finished;
                    delay.add(elapsed);
                }
            }
        }
    }
    void resize(int i,double when,double cap,Output& o,bool tail=false) {
        if(when<now || i<0 || i>=N || !(cap>0. && std::isfinite(cap)))
            throw std::logic_error("invalid speed change");
        now=when;
        auto& r=resources[i];
        r.settle(now);
        if(!tail && r.capacity!=cap)
            for(auto& q:r.jobs) account(i,q,r.residual(q),o,false);
        r.capacity=cap;
        if(!r.jobs.empty()) refresh(i);
    }
    void run_until(double when,bool inclusive,const Matrix& x,Output& o,bool tail=false) {
        if(when<now) throw std::logic_error("event before previous time");
        while(!cal.empty() && (inclusive ? cal.top().time<=when : cal.top().time<when))
            advance(x,o,tail);
        now=when;
    }
    vector<Change> timeline(int k,bool record) {
        vector<Change> shifts;
        for(int i=0;i<N;++i) {
            const int m=tape->layout.workers[i];
            const double expected=m*frames.back().core[i];
            auto entries=schedule(background_key,k,i,m,expected,contract(background_key,record ? k : t-1,i,supply_mode));
            if(entries.empty() || entries.front().time!=period_s*k)
                throw std::logic_error("missing initial capacity");
            double area=0.,low=0.;
            for(size_t j=0;j<entries.size();++j) {
                double dt=(j+1<entries.size()?entries[j+1].time:period_s*(k+1.))-entries[j].time;
                if(dt<0.) throw std::logic_error("interval order");
                area+=entries[j].rate*dt;
                if(entries[j].rate<expected) low+=dt;
            }
            if(abs(area-expected*period_s)>2.e-8*period_s)
                throw std::logic_error("per-node service budget drift");
            if(record) {energy[i]=area;busy[i]=low;changes[i]=double(entries.size()-1);}
            if(supply_mode!=8) shifts.insert(shifts.end(),entries.begin(),entries.end());
        }
        sort(shifts.begin(),shifts.end(),[](const Change& a,const Change& b) {
            return a.time<b.time || (a.time==b.time && a.node<b.node);
        });
        return shifts;
    }
    void step(const uint8_t* raw, double* out, uint64_t* fp) {
        if (t>=horizon) throw std::logic_error("stream already drained");
        const Matrix x(raw,tape->layout);
        Output o(out,N,R,D);
        enter_frame();
#ifdef EDGE190
        const auto marks=Tape::arrivals(t,cursor);
#else
        const auto marks=tape->arrivals(t);
#endif
        const auto shifts=timeline(t,true);
        size_t next=0;
        auto update=[&](double until) {
            while(next<shifts.size() && shifts[next].time<=until) {
                auto c=shifts[next++];
                run_until(c.time,true,x,o);
                resize(c.node,c.time,c.rate,o);
            }
        };
        const double end=period_s*(t+1.);
        std::vector<unsigned char> seen(marks->size());
        const auto first=arrivals;
        // Periods are [start,end). At equal timestamps completions precede
        // arrivals. An event exactly at end sees the next deployment, or
        // the frozen last deployment if the stream is being drained.
        for (const auto& a:*marks) {
            if(a.id-first>=seen.size() || seen[a.id-first]++)
                throw std::runtime_error("missing or duplicate request");
            update(a.time);
            while (!cal.empty() && cal.top().time<=a.time) advance(x,o,false);
            admit(a,o);
        }
        update(end);
        while (!cal.empty() && cal.top().time<end) advance(x,o,false);
        now=end;
        Sum ages;
        size_t count=0;
        for (int i=0;i<R+AP;++i) {
            auto& r=resources[i];
            r.settle(now);
            count+=r.jobs.size();
            for(auto& q:r.jobs) {
                account(i,q,r.residual(q),o,false);
                ages.add(now-q.birth);
            }
        }
        if(count+finished!=arrivals) throw runtime_error("inventory mismatch");
        std::copy_n(o.dwell,D,o.ordinary);
        o.stats[8]=double(count);
        ++t;
        if (t==horizon) {
            if(supply_mode==8) {
                while(!cal.empty()) advance(x,o,true);
            } else {
                // The last service catalog and background budget persist.
                // An unlucky low instantaneous share is never held forever.
                for(int j=t;!cal.empty();++j) {
                    auto more=timeline(j,false);
                    for(auto c:more) {
                        while(!cal.empty() && cal.top().time<=c.time) advance(x,o,true);
                        if(cal.empty()) break;
                        resize(c.node,c.time,c.rate,o,true);
                    }
                    while(!cal.empty() && cal.top().time<period_s*(j+1.)) advance(x,o,true);
                }
            }
            ages={};
            count=0;
        }
        Sum tail;
        for (int i=0;i<D;++i) {
            area.add(o.dwell[i]);
            tail.add(o.dwell[i]-o.ordinary[i]);
        }
        if (arrivals!=finished+count ||
            std::abs(area.value-delay.value-ages.value)>1.e-7+1.e-10*area.value)
            throw std::runtime_error("request count or residence conservation failure");
        o.stats[0]=double(arrivals);
        o.stats[1]=double(finished);
        o.stats[2]=double(count);
        o.stats[3]=ages.value;
        o.stats[4]=delay.value;
        o.stats[5]=area.value;
        o.stats[6]=now;
        o.stats[7]=double(t==horizon);
        o.stats[9]=tail.value;
        fp[0]=fingerprint;
        fp[1]=arrivals;
        fp[2]=decisions;
        fp[3]=finished;
    }

    void state(double* out) const {
#ifdef EDGE190
        if(t>=horizon) throw std::logic_error("no state after settlement");
#endif
        const auto& l=tape->layout;
        const Frame f=t<horizon ? tape->frame(t) : frames.back();
        for (int n=0;n<N;++n) {
            *out++=l.workers[n]*f.core[n];
            *out++=l.ram[n];
            *out++=l.ssd[n];
        }
        for (int m:l.workers) *out++=m;
        for (int s=0;s<8;++s) for (int j=0;j<model::LEN[s];++j) {
            const int i=model::START[s]+j;
            *out++=s;
            *out++=j;
            *out++=model::LEN[s];
            *out++=f.work[i];
            *out++=f.input[i];
            *out++=j+1<model::LEN[s] ? f.input[i+1] : 0.;
            *out++=model::STAGE_RAM[i];
            *out++=model::STAGE_SSD[i];
        }
        out=std::copy_n(f.alpha,8,out);
        out=std::copy_n(f.beta,8,out);
        out=std::copy_n(l.kernel,S,out);
        out=std::copy_n(std::begin(l.hardware),N,out);
        for (const auto& row:l.factor) out=std::copy_n(std::begin(row),N,out);
        for (int e=0;e<E;++e) {
            *out++=l.edge[e][0];
            *out++=l.edge[e][1];
            *out++=link_rate(e);
        }
        std::fill_n(out,N*N*E+S*R*4,0.);
        for (int i=0;i<N;++i) for (int j=0;j<N;++j) {
            for (int h=0;h<hops(l,i,j);++h) out[l.path[i][j][h]]=1.;
            out+=E;
        }
#ifdef EDGE190
        auto* extra=out+S*R*4;
        for(int a=0;a<AP;++a) *extra++=l.ingress[a];
        for(int e=0;e<E;++e) *extra++=l.rate[e];
        for(const auto& xy:l.xy) { *extra++=xy[0]; *extra++=xy[1]; }
        std::fill_n(extra,S*AP*2,0.);
        for(int a=0;a<AP;++a) for(const auto& q:resources[R+a].jobs) {
            auto* radio=extra+(q.stage*AP+a)*2;
            ++radio[0];
            radio[1]+=q.remaining/radio_mbps;
        }
#endif
        for(int i=0;i<R;++i) for(const auto& q:resources[i].jobs) {
            double* row=out+q.stage*R*4;
            ++row[i*4];
            row[i*4+1]+=q.remaining/(i<N ? f.core[i]*l.workers[i] : link_rate(i-N));
            if(i>=N) {
                ++row[q.dst*4+2];
                row[q.dst*4+3]+=frames[q.frame].work[q.stage]*l.factor[q.stage][q.dst]
                                 /(f.core[q.dst]*l.workers[q.dst]);
            }
        }
    }
};

thread_local char message[512]{};
void error() noexcept {
    try { throw; }
    catch (const std::exception& e) { std::snprintf(message,sizeof(message),"%s",e.what()); }
    catch (...) { std::snprintf(message,sizeof(message),"unknown edge187 failure"); }
}
World& checked(void* ptr) {
    if (!ptr) throw std::invalid_argument("null world");
    return *static_cast<World*>(ptr);
}
} // namespace
} // namespace edge187

#ifdef _WIN32
#define EDGE187_API extern "C" __declspec(dllexport)
#else
#define EDGE187_API extern "C" __attribute__((visibility("default")))
#endif
#ifdef EDGE190
EDGE187_API int edge190_nodes(void* ptr) { return ptr ? edge187::checked(ptr).N : -1; }
EDGE187_API int edge190_edges(void* ptr) { return ptr ? edge187::checked(ptr).E : -1; }
#endif
EDGE187_API const char* edge187_error() { return edge187::message; }
EDGE187_API void* edge187_create(uint64_t seed,const double* table,int mode,int periods) {
    try {
        if (!table || periods<1) throw std::invalid_argument("invalid table or horizon");
#ifdef EDGE190
        if (mode!=20) throw std::invalid_argument("incompatible physical ABI");
#endif
        return new edge187::World(seed,table,mode,periods);
    } catch (...) { edge187::error(); return nullptr; }
}
EDGE187_API void* edge187_fork(void* ptr,int periods) {
    try {
        const auto& w=edge187::checked(ptr);
        if (w.t>=w.horizon || periods<=w.t) throw std::invalid_argument("invalid fork horizon");
        auto* child=new edge187::World(w);
        child->horizon=periods;
        return child;
    } catch (...) { edge187::error(); return nullptr; }
}
EDGE187_API void edge187_delete(void* ptr) { delete static_cast<edge187::World*>(ptr); }
EDGE187_API int edge187_state(void* ptr,double* out) {
    try {
        if (!out) throw std::invalid_argument("missing state buffer");
        edge187::checked(ptr).state(out);
        return 0;
    } catch (...) { edge187::error(); return -1; }
}
EDGE187_API int edge187_step(void* ptr,const uint8_t* x,double* out,uint64_t* fp) {
    try {
        if (!x || !out || !fp) throw std::invalid_argument("missing step buffer");
        edge187::checked(ptr).step(x,out,fp);
        return 0;
    } catch (...) { edge187::error(); return -1; }
}
EDGE187_API int edge187_histogram(void* ptr,uint64_t* counts) {
    try {
        if (!counts) throw std::invalid_argument("missing histogram buffer");
        const auto& h=edge187::checked(ptr).histogram;
        std::copy(h.begin(),h.end(),counts);
        return 0;
    } catch (...) { edge187::error(); return -1; }
}



EDGE187_API int edge187_supply(void* ptr,double* out) {
    try {
        if(!out) throw std::invalid_argument("missing budget output");
        const auto& w=edge187::checked(ptr);
        std::copy_n(std::begin(w.energy),w.nodes(),out);
        std::copy_n(std::begin(w.busy),w.nodes(),out+w.nodes());
        std::copy_n(std::begin(w.changes),w.nodes(),out+2*w.nodes());
        return 0;
    } catch (...) { edge187::error(); return -1; }
}

EDGE187_API int edge187_contract(void* ptr,double* out) {
    try {
        if (!out) throw std::invalid_argument("missing background state");
        const auto& w=edge187::checked(ptr);
#ifdef EDGE190
        if(w.t>=w.horizon) throw std::logic_error("no contract after settlement");
#endif
        for(int n=0;n<w.nodes();n++) {
            int c=edge187::contract(w.background_key,w.t,n,w.supply_mode);
            out[n]=c==8 ? 0. : c==10 ? 2. : c==11 ? 10. : 30.;
        }
        return 0;
    } catch (...) { edge187::error(); return -1; }
}
