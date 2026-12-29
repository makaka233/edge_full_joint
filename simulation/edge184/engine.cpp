// REBUILD184. One live event per request, ordered by completion time and
// submission serial. All work-conserving queues are non-preemptive FCFS.
#include "frame.hpp"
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

namespace edge184 {
namespace {
constexpr int N = 32, S = 22, E = 104, R = N + E, D = S*R + N;
constexpr int H = (24 + 20 + 1) * 1024 + 2;
constexpr double period_s = 7200., reply_mbit = 128. * 8. / 1.e6, radio_mbps = 300.;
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
    explicit Output(double* out) : stats(out), dwell(out+10), ordinary(dwell+D),
        served(ordinary+D), od(served+S*R), completed(od+S*N*N),
        windows(completed+S*N), queue(windows+8*N*8) {
        std::fill(out,queue+S*R,0.);
    }
};
struct Matrix {
    int num[S]{}, ids[S][N];
    Matrix(const uint8_t* x, const Layout& l) {
        double ram[N]{}, ssd[N]{};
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
struct Request {
    double birth, unpaid, start;
    uint64_t key;
    int frame, access, stage, stop, src, dst, hop;
    int r; // CPU, then directed link, then AP uplink, then AP downlink.
    bool returning;
};
struct Event {
    double time;
    uint64_t serial;
    size_t id;
};
struct Later {
    bool operator()(const Event& a, const Event& b) const {
        return a.time>b.time || (a.time==b.time && a.serial>b.serial);
    }
};

// heap has one entry per outstanding request. Slots are local to the fork.
// Replacing the root avoids removing and reinserting every message hop.
struct Calendar {
    std::vector<Event> heap;
    std::vector<Request> slots;
    std::vector<size_t> spare;
    uint64_t serial=0;
    size_t acquire() {
        if (spare.empty()) { slots.emplace_back(); return slots.size()-1; }
        const auto id=spare.back();
        spare.pop_back();
        return id;
    }
    void insert(size_t id, double t) {
        heap.push_back({t,++serial,id});
        std::push_heap(heap.begin(),heap.end(),Later{});
    }
    void replace(Event e) {
        size_t i=0;
        for (size_t c=1;c<heap.size();c=2*i+1) {
            if (c+1<heap.size() && Later{}(heap[c],heap[c+1])) ++c;
            if (!Later{}(e,heap[c])) break;
            heap[i]=heap[c];
            i=c;
        }
        heap[i]=e;
    }
    void release(size_t id) {
        spare.push_back(id);
        const Event last=heap.back();
        heap.pop_back();
        if (!heap.empty()) replace(last);
    }
};

struct World {
    std::shared_ptr<Tape> tape;
    uint64_t route_key;
    int horizon, t=0;
    double now=0.;
    std::vector<Frame> frames; // only periods already entered
    Calendar cal;
    std::array<uint64_t,H> histogram{};
    uint64_t fingerprint=14695981039346656037ULL, arrivals=0, decisions=0, finished=0;
    Sum area, delay;
    // Absolute reservations, one line per CPU worker or directed channel.
    // For an FCFS queue of identical workers the next submitted job must
    // start on the earliest-free worker; later jobs can never displace it.
    double free_cpu[N][12]{}, free_line[E+2*N]{};

    World(uint64_t seed, const double* table, int mode, int periods)
        : tape(std::make_shared<Tape>(seed,table,mode)),
          route_key(mix64(seed ^ 0x9f6adc1745b131aaULL)), horizon(periods) {
        const auto& l=tape->layout;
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
            if (l.len[a][b]<0 || l.len[a][b]>N) throw std::runtime_error("route length");
            for (int h=0;h<l.len[a][b];++h) {
                const int e=l.path[a][b][h];
                if (e<0 || e>=E || l.edge[e][0]!=v) throw std::runtime_error("broken route");
                v=l.edge[e][1];
            }
            if (v!=b) throw std::runtime_error("route destination");
        }
    }
    void enter_frame() {
        const Frame f=tape->frame(t);
        for (double c:f.core)
            if (!(c>0. && std::isfinite(c))) throw std::runtime_error("core speed");
        for (int i=0;i<S;++i)
            if (!(f.work[i]>0. && f.input[i]>0. && std::isfinite(f.work[i]+f.input[i])))
                throw std::runtime_error("stage work or input");
        if (t && !cal.heap.empty()) {
            // Remaining work of each running job is (finish-now)*old_speed.
            // Every worker on this node changes speed together. The same
            // monotone map preserves the FCFS order of all queued starts and
            // finishes, including reservations that span multiple frames.
            double scale[N];
            for (int n=0;n<N;++n) {
                scale[n]=frames.back().core[n]/f.core[n];
                for (double& u:free_cpu[n]) if (u>now) u=now+(u-now)*scale[n];
            }
            for (auto& event:cal.heap) {
                auto& q=cal.slots[event.id];
                if (q.r>=N) continue;
                if (q.start>now) q.start=now+(q.start-now)*scale[q.r];
                event.time=now+(event.time-now)*scale[q.r];
            }
            std::make_heap(cal.heap.begin(),cal.heap.end(),Later{});
        }
        frames.push_back(f);
    }
    double on_line(Request& q, int r, double service) {
        q.r=r;
        auto& u=free_line[r-N];
        q.start=std::max(now,u);
        u=q.start+service;
        return u;
    }
    double transmit(Request& q) {
        const auto& l=tape->layout;
        if (q.hop<l.len[q.src][q.dst]) {
            const int edge=l.path[q.src][q.dst][q.hop++];
            const double size=q.returning ? reply_mbit : frames[q.frame].input[q.stage];
            return on_line(q,N+edge,size/l.rate[edge]);
        }
        if (q.returning) return on_line(q,R+N+q.access,reply_mbit/radio_mbps);
        q.r=q.dst;
        auto* line=free_cpu[q.dst];
        auto& ready=*std::min_element(line,line+l.workers[q.dst]);
        q.start=std::max(ready,now);
        const double work=frames[q.frame].work[q.stage]*l.factor[q.stage][q.dst];
        ready=q.start+work/frames.back().core[q.dst];
        return ready;
    }
    double dispatch(Request& q, const Matrix& x, Output& o, bool tail) {
        q.dst=x.sample(q.key,q.stage);
        ++decisions;
        if (!tail) ++o.od[(q.stage*N+q.src)*N+q.dst];
        q.hop=0;
        return transmit(q);
    }
    void admit(const Arrival& a, Output& o) {
        const int s=a.service;
        const int bin=int((a.time-period_s*t)/900.);
        if (a.id!=arrivals || unsigned(a.access)>=N || unsigned(s)>=8 ||
            unsigned(bin)>=8 || a.time<now || !std::isfinite(a.time))
            throw std::runtime_error("external stream ordering, time or identity");
        ++o.windows[(bin*N+a.access)*8+s];
        ++arrivals;
        fingerprint=(fingerprint^bits_of(a.time))*prime;
        fingerprint=(fingerprint^(uint64_t(a.user)*256+a.access*8+s))*prime;
        now=a.time;
        const auto id=cal.acquire();
        auto& q=cal.slots[id];
        q.birth=q.unpaid=now;
        q.key=mix64(route_key ^ a.id);
        q.frame=t;
        q.stage=model::START[s];
        q.stop=q.stage+model::LEN[s];
        q.access=q.src=a.access;
        q.returning=false;
        const double end=on_line(q,R+a.access,frames.back().input[q.stage]/radio_mbps);
        cal.insert(id,end);
    }
    void charge(Request& q, Output& o, bool tail) const {
        const double dt=now-q.unpaid;
        if (!(dt>=0.)) throw std::runtime_error("resource clock reversed");
        if (q.r>=R) {
            o.dwell[S*R+q.access]+=dt;
        } else {
            const int k=q.stage*R+q.r;
            o.dwell[q.r<N ? q.stage*N+q.r : S*N+q.stage*E+(q.r-N)]+=dt;
            if (!tail) {
                const double wait=std::clamp(q.start-q.unpaid,0.,dt);
                o.queue[k]+=wait;
                const double service=dt-wait;
                o.served[k]+=q.r<N ? service/tape->layout.workers[q.r] : service;
            }
        }
        q.unpaid=now;
    }
    void advance(const Matrix& x, Output& o, bool tail) {
        const auto e=cal.heap.front();
        auto& q=cal.slots[e.id];
        if (!(e.time>=now && std::isfinite(e.time))) throw std::runtime_error("invalid event");
        now=e.time;
        charge(q,o,tail);
        double next;
        if (q.r>=R+N) {
            const double elapsed=now-q.birth;
            ++histogram[bucket(elapsed)];
            ++finished;
            delay.add(elapsed);
            cal.release(e.id);
            return;
        } else if (q.r>=R) {
            next=dispatch(q,x,o,tail); // Upload completed.
        } else if (q.r>=N) {
            next=transmit(q);         // One full store-and-forward hop completed.
        } else {
            if (!tail) ++o.completed[q.stage*N+q.r];
            q.src=q.r;
            if (q.stage+1<q.stop) {
                ++q.stage;
                next=dispatch(q,x,o,tail);
            } else {
                q.returning=true;
                q.dst=q.access;
                q.hop=0;
                next=transmit(q);
            }
        }
        if (!(next>now && std::isfinite(next))) throw std::runtime_error("invalid service interval");
        cal.replace({next,++cal.serial,e.id});
    }
    void step(const uint8_t* raw, double* out, uint64_t* fp) {
        if (t>=horizon) throw std::logic_error("stream already drained");
        const Matrix x(raw,tape->layout);
        Output o(out);
        enter_frame();
        const auto marks=tape->arrivals(t);
        const double end=period_s*(t+1.);
        // Periods are [start,end). At equal timestamps completions precede
        // arrivals. An event exactly at end sees the next deployment, or
        // the frozen last deployment if the stream is being drained.
        for (const auto& a:*marks) {
            while (!cal.heap.empty() && cal.heap.front().time<=a.time) advance(x,o,false);
            admit(a,o);
        }
        while (!cal.heap.empty() && cal.heap.front().time<end) advance(x,o,false);
        now=end;
        Sum ages;
        for (const auto& event:cal.heap) {
            auto& q=cal.slots[event.id];
            charge(q,o,false);
            ages.add(now-q.birth);
        }
        std::copy_n(o.dwell,D,o.ordinary);
        o.stats[8]=double(cal.heap.size());
        ++t;
        if (t==horizon) {
            while (!cal.heap.empty()) advance(x,o,true);
            ages={};
        }
        Sum tail;
        for (int i=0;i<D;++i) {
            area.add(o.dwell[i]);
            tail.add(o.dwell[i]-o.ordinary[i]);
        }
        if (arrivals!=finished+cal.heap.size() ||
            std::abs(area.value-delay.value-ages.value)>1.e-7+1.e-10*area.value)
            throw std::runtime_error("request count or residence conservation failure");
        o.stats[0]=double(arrivals);
        o.stats[1]=double(finished);
        o.stats[2]=double(cal.heap.size());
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
            *out++=j+1<model::LEN[s] ? f.input[i+1] : reply_mbit;
            *out++=model::STAGE_RAM[i];
            *out++=model::STAGE_SSD[i];
        }
        out=std::copy_n(f.alpha,8,out);
        out=std::copy_n(f.beta,8,out);
        out=std::copy_n(l.kernel,S,out);
        out=std::copy_n(l.hardware,N,out);
        for (const auto& row:l.factor) out=std::copy_n(row,N,out);
        for (int e=0;e<E;++e) {
            *out++=l.edge[e][0];
            *out++=l.edge[e][1];
            *out++=l.rate[e];
        }
        std::fill_n(out,N*N*E+S*R*4,0.);
        for (int i=0;i<N;++i) for (int j=0;j<N;++j) {
            for (int h=0;h<l.len[i][j];++h) out[l.path[i][j][h]]=1.;
            out+=E;
        }
        for (const auto& e:cal.heap) {
            const auto& q=cal.slots[e.id];
            if (q.r>=R) continue;
            double* row=out+q.stage*R*4;
            ++row[q.r*4];
            double seconds=e.time-std::max(now,q.start);
            // Reservations are still in the old frame until the next step.
            if (q.r<N) seconds*=frames.back().core[q.r]/f.core[q.r];
            row[q.r*4+1]+=seconds;
            if (q.r>=N && !q.returning) {
                ++row[q.dst*4+2];
                row[q.dst*4+3]+=frames[q.frame].work[q.stage]*l.factor[q.stage][q.dst]/f.core[q.dst];
            }
        }
    }
};

thread_local char message[512]{};
void error() noexcept {
    try { throw; }
    catch (const std::exception& e) { std::snprintf(message,sizeof(message),"%s",e.what()); }
    catch (...) { std::snprintf(message,sizeof(message),"unknown edge184 failure"); }
}
World& checked(void* ptr) {
    if (!ptr) throw std::invalid_argument("null world");
    return *static_cast<World*>(ptr);
}
} // namespace
} // namespace edge184

#ifdef _WIN32
#define EDGE184_API extern "C" __declspec(dllexport)
#else
#define EDGE184_API extern "C" __attribute__((visibility("default")))
#endif
EDGE184_API const char* edge184_error() { return edge184::message; }
EDGE184_API void* edge184_create(uint64_t seed,const double* table,int mode,int periods) {
    try {
        if (!table || periods<1) throw std::invalid_argument("invalid table or horizon");
        return new edge184::World(seed,table,mode,periods);
    } catch (...) { edge184::error(); return nullptr; }
}
EDGE184_API void* edge184_fork(void* ptr,int periods) {
    try {
        const auto& w=edge184::checked(ptr);
        if (w.t>=w.horizon || periods<=w.t) throw std::invalid_argument("invalid fork horizon");
        auto* child=new edge184::World(w);
        child->horizon=periods;
        return child;
    } catch (...) { edge184::error(); return nullptr; }
}
EDGE184_API void edge184_delete(void* ptr) { delete static_cast<edge184::World*>(ptr); }
EDGE184_API int edge184_state(void* ptr,double* out) {
    try {
        if (!out) throw std::invalid_argument("missing state buffer");
        edge184::checked(ptr).state(out);
        return 0;
    } catch (...) { edge184::error(); return -1; }
}
EDGE184_API int edge184_step(void* ptr,const uint8_t* x,double* out,uint64_t* fp) {
    try {
        if (!x || !out || !fp) throw std::invalid_argument("missing step buffer");
        edge184::checked(ptr).step(x,out,fp);
        return 0;
    } catch (...) { edge184::error(); return -1; }
}
EDGE184_API int edge184_histogram(void* ptr,uint64_t* counts) {
    try {
        if (!counts) throw std::invalid_argument("missing histogram buffer");
        const auto& h=edge184::checked(ptr).histogram;
        std::copy(h.begin(),h.end(),counts);
        return 0;
    } catch (...) { edge184::error(); return -1; }
}
