// Source-compatible evaluation build. Use the shared native_api surface for
// all physics. Only expose a read-only view of the shadow accounting below.
#define REBUILD166_AUDIT
#include "native_api.cpp"
extern "C" FAST_API int rebuild166_open(void* x){
    if(!x)return -1;
    auto& env=*static_cast<simulation::Environment*>(x);
    if(env.engine.now!=0 || env.periods()<1 || env.periods()>168)return -1;
    env.engine.ledger166.horizon=env.periods();
    return 0;
}

extern "C" FAST_API int rebuild166_read(void* x,double* out,size_t length){
    if(!x || !out || length!=10*704+3*22*104+2*136+6144+20)return -1;
    try{
        auto& env=*static_cast<simulation::Environment*>(x);
        auto& e=env.engine;
        auto& a=e.ledger166;
        if(a.horizon!=env.periods())return -2;
        const double t=e.now;
        e.scan121(false); // read-only exact work census
        array<double,704> live{},age{},radio{},layout{};
        array<double,22*104> suffix{};
        auto wire=a.wire_time,shared=a.wire_shared;
        array<double,136> busy{},overlap{};
        double scored_age=0,old_live=0,disabled=0,wire_count=0;
        for(const auto& q:e.ring_requests)if(q.state==1){
            const int k=STAGES[START[q.service]+q.stage];
            const int dest=q.active_res>=136?q.access:q.dest;
            const int cell=k*32+dest;
            if(q.active_res<0 || q.active_res>=168 || dest<0 || dest>=32)return -3;
            ++live[cell];age[cell]+=t-q.at;
            if(q.at<7200.*env.periods())scored_age+=t-q.at;
            if(q.frame+1<e.profile.frames.size())++old_live;
            if(q.active_res>=136)++radio[cell];
            else if(!e.eligible[k][dest])++disabled;
            for(int i=0;i<32;i++)if(e.eligible[k][i]>1)return -4;
        }
        for(int k=0;k<22;k++)for(int j=0;j<32;j++)layout[k*32+j]=e.eligible[k][j];
        double backlog_error=0;
        for(int i=0;i<168;i++){
            const auto& r=e.resources[i];const auto& c=a.timers[i];
            if(int(r.jobs.size())!=c.active)return -5;
            if(i<136){busy[i]=c.occupied(t);overlap[i]=c.overlap(t);}
            long double work=0;
            for(const auto& job:r.jobs){
                const auto& q=e.R(job.owner);
                if(q.active_res!=i || job.id!=q.active_job)return -6;
                work+=r.left(job,t-r.last);
                if(i<32 || i>=136)continue;
                auto h=a.wires.at(q.id);++wire_count;
                const int k=STAGES[START[q.service]+q.stage];
                if(h.resource!=i || h.cell!=32*k+q.dest ||
                   ROUTE[q.src][q.dest][job.hop]!=i-32)return -7;
                wire[h.cell]+=t-h.start;shared[h.cell]+=c.overlap(t)-h.overlap;
                for(int b=job.hop+1;b<ROUTE_L[q.src][q.dest];b++)
                    ++suffix[k*104+ROUTE[q.src][q.dest][b]];
            }
            backlog_error=max(backlog_error,abs(double(work)-simulation::remaining(r,t)));
        }
        if(wire_count!=a.wires.size())return -8;
        auto put=[&](const auto& array){out=copy(array.begin(),array.end(),out);};
        put(live);put(age);put(radio);put(layout);put(a.dispatched);put(a.finished);
        put(a.radio_in);put(a.radio_out);put(wire);put(shared);
        put(a.joined);put(a.planned);put(suffix);put(busy);put(overlap);
        for(int i=0;i<24;i++){
            int b=int(t/900.)-1-i;
            if(b>=0 && a.tags[b%24]==b+1)put(a.arrival_bins[b%24]);
            else{fill_n(out,256,0.);out+=256;}
        }
        array<double,20> meta{t,double(a.arrivals),double(a.completed),double(a.pending),
            double(a.delay),scored_age,double(a.area+static_cast<long double>(t-a.last)*a.pending),
            a.high_duration(t),double(a.background),double(a.old),double(a.old_changed),
            old_live,disabled,double(e.profile.frames.size()),double(e.stats.decisions),
            double(e.stats.completed),double(e.stats.events),backlog_error,
            double(e.layout_ready),double(e.tail_checks130)};
        put(meta);return 0;
    }catch(...){return -9;}
}

// Independent materialization of each queued job at the observation boundary.
// No calls to settle(), no changes to service, dispatch or event ordering.
extern "C" FAST_API int rebuild166_work(void* x,double* out,size_t n){
    if(!x || !out || n!=168)return -1;
    const auto& e=static_cast<simulation::Environment*>(x)->engine;
    array<long double,168> w{};
    for(int i=0;i<136;i++){
        const auto& r=e.resources[i];
        int p=i<32?i:i+32;
        for(const auto& job:r.jobs)w[p]+=r.left(job,e.now-r.last);
    }
    for(const auto& q:e.ring_requests)if(q.state==1 && q.active_res>=32 && q.active_res<136)
        w[32+q.dest]+=e.profile.frames.at(q.frame).work[STAGES[START[q.service]+q.stage]];
    for(int i=0;i<168;i++)out[i]=double(w[i])/e.resources[i<32?i:i-32].cap;
    return 0;
}
