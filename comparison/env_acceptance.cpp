// ENV_IMPLEMENT01: observations for a continuous, bounded-memory run.
// Compile the same event kernel and the existing comparison policies.
#define ENV_ACCEPTANCE
#include "physical.cpp"
#include <shared_mutex>
#include <mutex>

// Checkpoint RNG stream parsing must not overlap the native numerical runtime.
// Shared stepping retains parallelism. Restore owns the gate exclusively.
static std::shared_mutex review_runtime_gate;

namespace envcheck {
struct ClassStats {
    uint64_t arrivals=0, completed=0;
    double times[5]{}; // delay, radio, ingress, interstage, CPU
    std::vector<uint64_t> bins;
};
struct Monitor {
    Engine engine{"A"};
    ClassStats classes[10];
    int mode, live=0, peak=0, horizon, submitted=0;
    double since=-1, longest=0., error=0.;
    uint64_t path_hash=0;
    // N, choices, gap, transitions, same, forced remote, both, local/remote
    // preferred, advantage (estimated seconds), hop count and forced-only-local.
    double metrics[28][14]{};
    explicit Monitor(int policy,int periods): mode(policy),horizon(periods) {}
    void count(int step){
        live+=step;
        peak=max(peak,live);
        if(live>2500 && since<0){
            since=engine.now;
            engine.review_stop=since+30.;
        }else if(live<=2500 && since>=0){
            longest=max(longest,engine.now-since);
            engine.review_stop=numeric_limits<double>::infinity();
            since=-1;
        }
    }
};
static thread_local Monitor* current=nullptr;
static void arrival(Engine&e,int id){
    current->count(1);
    const auto&q=e.R(id);
    if(q.at<7200.*current->horizon)current->classes[q.service].arrivals++;
}
static void finish(int id,double now,int cancelled){
    auto&m=*current;
    m.count(-1);
    const auto&q=m.engine.R(id);
    if(cancelled)throw runtime_error("unexpected cancellation");
    if(q.at>=7200.*m.horizon)return;
    auto&c=m.classes[q.service];
    c.completed++;
    double seconds=now-q.at;
    c.times[0]+=seconds;
    double err=seconds;
    for(int i=0;i<4;i++){c.times[i+1]+=q.elapsed[i];err-=q.elapsed[i];}
    m.error=max(m.error,abs(err));
    // Integer millisecond histogram, no truncation. Report the containing ms bin.
    size_t idx=size_t(seconds*1000);
    if(idx>=c.bins.size())c.bins.resize(idx+1);
    ++c.bins[idx];
}
static inline double remaining(Engine&e,int r){
    const auto &res=e.resources[r];
    double dt=e.now-res.last, total=0.;
    for(const auto&job:res.jobs)total+=max(0.,job.remaining-job.rate*dt);
    return total;
}
// The 24-feature baseline only reads these features on eligible nodes.
// Reproduce the float32 boundary (including log1p/expm1) of load_aware.
static inline double encoded(double v){
    return v<=0. ? 0. : expm1(float(log1p(v)));
}
static int pick(Engine&e,int rid,int k){
    auto &m=*current;
    auto &q=e.R(rid);
    const int a=q.src;
    int next=(q.stage+1<LEN[q.service])?k+1:-1;
    const double inf=numeric_limits<double>::infinity();
    double best=inf, second=inf, local=inf, remote=inf;
    int target=-1;
    double known[32],wire[104];
    uint32_t seen=0;
    uint64_t bits[2]={};
    auto cost=[&](int u,int v){
        double t=0.;
        for(int h=0;h<ROUTE_L[u][v];++h){
            int b=ROUTE[u][v][h];uint64_t flag=1ULL<<(b%64);
            if(!(bits[b/64]&flag)){
                bits[b/64]|=flag;
                wire[b]=remaining(e,b+32)/BANDWIDTH[b];
            }
            t+=wire[b];
        }
        return t;
    };
    for(const auto &host:e.hosts_by_speed[k]){
        int j=host.node;
        double cpu=encoded(remaining(e,j)/CPU[j])+encoded(e.inflight_cpu_work[j]/CPU[j]);
        double route=float(PATH_TIME[a][j]*INPUT[k])+encoded(cost(a,j));
        double follow=0.;
        if(next>=0){
            follow=inf;
            for(auto candidate:e.hosts_by_speed[next]){
                int n=candidate.node;
                if(!(seen&(1u<<n))){
                    seen|=1u<<n;
                    known[n]=(remaining(e,n)+e.inflight_cpu_work[n]+WORK[next])/CPU[n];
                }
                if(known[n]<follow)
                    follow=min(follow,PATH_TIME[j][n]*INPUT[next]+cost(j,n)+known[n]);
            }
        }
        double value=max(cpu,route)+(2.*float(WORK[k]/2.))/(20.*float(CPU[j]/20.))+.45*encoded(follow);
        if(value<best || (value==best&&j<target)){second=best;best=value;target=j;}
        else second=min(second,value);
        if(a==j)local=value;else remote=min(remote,value);
    }
    if(m.mode!=0){
        // Call the real frozen score (1) or full 24-feature callback (2).
        e.review_pick=nullptr;
        int original=e.pick(rid,k);
        e.review_pick=pick;
        if(m.mode==2 && original!=target)throw runtime_error("24-feature pick mismatch");
        target=original;
    }else ++e.stats.decisions;
    if(target<0 || !e.eligible[k][target])throw runtime_error("illegal destination");
    m.path_hash=(m.path_hash^uint32_t(target+32*k))*1099511628211ULL;
    if(q.at<7200.*m.horizon){
        auto *z=m.metrics[k];++z[0];
        if(isfinite(second)){++z[1];z[2]+=second-best;}
        if(q.stage){
            ++z[3]; z[4]+=target==a; z[5]+=!isfinite(local);
            if(isfinite(local)&&isfinite(remote)){
                ++z[6];
                if(local<remote){++z[7];z[9]+=remote-local;}
                if(remote<local){++z[8];z[10]+=local-remote;}
            }
            z[11]+=ROUTE_L[a][target];
            z[12]+=!isfinite(remote);
            z[13]+=INPUT[k]*ROUTE_L[a][target];
        }
    }
    return target;
}
static double served(const Engine&e,int i){
    const auto&r=e.resources[i];
    double done=r.served;
    for(const auto&j:r.jobs)done+=min(j.remaining,max(e.now-r.last,0.)*j.rate);
    return done/r.cap;
}
}
using namespace envcheck;
extern "C" FAST_API Monitor *review_create(int mode,int periods){
    auto*m=new Monitor(mode,periods);
    auto&e=m->engine;
    e.use_compact_requests();
    if(mode==2)diagnostic_load_aware(&e);
    e.terminal_callback=finish;
    e.review_arrival=envcheck::arrival;
    e.review_pick=envcheck::pick;
    return m;
}
extern "C" FAST_API void review_delete(Monitor*m){delete m;}
extern "C" FAST_API int review_layout(Monitor*m,const unsigned char*x){
    return fast_set_layout(&m->engine,x);
}
// One chronological block at a time. All arrivals are in [now,end).
extern "C" FAST_API int review_step(Monitor*m,const Input*rows,int n,double end){
    std::shared_lock<std::shared_mutex> guard(review_runtime_gate);
    current=m;
    try{
        Engine&e=m->engine;
        for(int i=0;i<n;i+=64){
            int count=min(64,n-i);
            if(rows[i].t<e.now || rows[i+count-1].t>=end || rows[i].id!=m->submitted)
                throw runtime_error("discontinuous input");
            e.add_batch(rows+i,count);
            m->submitted+=count;
            e.advance(rows[i+count-1].t);
            if(e.now>=e.review_stop)return 1;
            e.pending_arrivals.clear(); // all type 2 events consumed
        }
        e.advance(end);
        if(e.now>=e.review_stop)return 1;
        if(m->live!=m->submitted-int(e.stats.completed))throw runtime_error("accounting drift");
        return 0;
    }catch(const exception&ex){cerr<<ex.what()<<"\n";return -1;}
}
extern "C" FAST_API int review_period(Monitor*m,int p,double*out){
    auto&e=m->engine;
    if(p<0||p>=int(e.periods.size()))return -1;
    const auto&z=e.periods[p];
    out[0]=z.arrived;out[1]=z.done;out[2]=z.delay_sum;
    return 0;
}
extern "C" FAST_API void review_report(Monitor*m,double*summary,double*classes,double*metrics,double*load){
    auto&e=m->engine;
    summary[0]=e.now;summary[1]=m->live;summary[2]=m->peak;
    summary[3]=max(m->longest,m->since<0?0.:e.now-m->since);
    summary[4]=e.stats.cap_error;summary[5]=m->error;
    summary[6]=e.stats.decisions;summary[7]=e.stats.completed;
    summary[8]=0.;
    for(int i=0;i<168;i++){
        load[i]=served(e,i);
        const Resource&r=e.resources[i];
        double rest=0.;
        for(const auto&j:r.jobs)rest+=max(0.,j.remaining-(e.now-r.last)*j.rate);
        summary[8]=max(summary[8],abs(r.submitted-load[i]*r.cap-rest));
    }
    for(auto&c:m->classes){
        *classes++=double(c.arrivals);*classes++=double(c.completed);
        for(double v:c.times)*classes++=v;
    }
    memcpy(metrics,m->metrics,sizeof(m->metrics));
}
extern "C" FAST_API int review_hist(Monitor*m,int s,uint64_t*out){
    auto&v=m->classes[s].bins;
    if(out&&!v.empty())memcpy(out,v.data(),v.size()*sizeof(uint64_t));
    return int(v.size());
}
extern "C" FAST_API uint64_t review_hash(Monitor*m){return m->path_hash;}
extern "C" FAST_API int review_snapshot(Monitor*m,const char*path){
    Engine&e=m->engine;
    auto old=e.scheduler_callback;
    e.scheduler_callback=nullptr;e.terminal_callback=nullptr;
    int code=0;
    try{e.save_checkpoint(path);}catch(...){code=-1;}
    e.scheduler_callback=old;e.terminal_callback=envcheck::finish;
    return code;
}

// D06 comparisons fork only at a fully consumed period boundary. The engine
// checkpoint deliberately excludes callback addresses and guard bookkeeping.
extern "C" FAST_API Engine *review_engine(Monitor*m){return &m->engine;}
extern "C" FAST_API Monitor *review_fork(const Monitor*src,const char*path){
    std::unique_lock<std::shared_mutex> guard(review_runtime_gate);
    if(src->mode!=0 || !src->engine.pending_arrivals.empty()){
        fprintf(stderr,"D06 fork rejected mode=%d pending=%zu path=%s\n",
                src->mode,src->engine.pending_arrivals.size(),path);
        return nullptr;
    }
    auto*m=new Monitor(src->mode,src->horizon);
    try{
        auto&e=m->engine;
        e.restore_checkpoint(path);
        if(e.now!=src->engine.now || fast_active(&e)!=src->live)
            throw runtime_error("D06 fork state mismatch");
        // The standard checkpoint carries the physical request fields but
        // deliberately omits PLACEMENT_DIAGNOSTICS. Restore those counters
        // from the still-frozen source before processing any further event.
        for(auto &q:e.ring_requests)if(q.state==1){
            const auto&prev=src->engine.ring_requests.at(size_t(q.id)%e.ring_requests.size());
            if(q.id!=prev.id || prev.state!=1)throw runtime_error("D06 ring mismatch");
            q.last_completion=prev.last_completion;
            memcpy(q.elapsed,prev.elapsed,sizeof(q.elapsed));
            memcpy(q.cpu_seconds,prev.cpu_seconds,sizeof(q.cpu_seconds));
            memcpy(q.wired_seconds,prev.wired_seconds,sizeof(q.wired_seconds));
            memcpy(q.host,prev.host,sizeof(q.host));
        }
        e.review_pick=envcheck::pick;
        e.review_arrival=envcheck::arrival;
        e.terminal_callback=envcheck::finish;
        e.review_stop=src->engine.review_stop;
        m->live=src->live;m->peak=src->peak;m->submitted=src->submitted;
        m->since=src->since;m->longest=src->longest;m->error=src->error;
        m->path_hash=src->path_hash;
        for(int k=0;k<10;k++)m->classes[k]=src->classes[k];
        memcpy(m->metrics,src->metrics,sizeof(m->metrics));
        return m;
    }catch(const exception&ex){
        fprintf(stderr,"D06 fork failed path=%s error=%s\n",path,ex.what());
        delete m;return nullptr;
    }catch(...){
        fprintf(stderr,"D06 fork failed path=%s error=nonstandard exception\n",path);
        delete m;return nullptr;
    }
}
