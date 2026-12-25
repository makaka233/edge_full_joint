// Windows audited build. All event handling and physical persistence stay native.
#define REBUILD168
#include "interface166.cpp"

namespace {
using Env = simulation::Environment;
template<class Stream> void observer168(Env& env, Stream& f) {
    constexpr bool writing = std::is_same_v<Stream,ofstream>;
    auto io=[&](auto& v) {
        if constexpr(writing) Engine::write_pod(f,v);
        else Engine::read_pod(f,v);
    };
    auto& e=env.engine;
    auto& a=e.ledger166;
    uint64_t version=1710001;
    int horizon=env.periods(),arm=env.arm129;
    double t=e.now;
    io(version);io(horizon);io(arm);io(t);
    if(version!=1710001 || horizon!=env.periods() || arm!=env.arm129 ||
       t!=e.now || env.stopped() || fmod(t,7200.)!=0 || a.horizon!=horizon)
        throw runtime_error("observer compatibility");
    io(a.timers);io(a.dispatched);io(a.finished);io(a.radio_in);io(a.radio_out);
    io(a.probe_start);io(a.probe_xor);io(a.probe_solo);io(a.probe_all);
    io(a.wire_time);io(a.wire_shared);io(a.joined);io(a.planned);
    io(a.arrival_bins);io(a.tags);io(a.arrivals);io(a.completed);io(a.pending);
    io(a.background);io(a.old);io(a.old_changed);io(a.last);io(a.high_since);
    io(a.area);io(a.delay);
    uint64_t n=a.high.size();io(n);
    if(n>uint64_t(a.arrivals))throw runtime_error("history extent");
    if constexpr(!writing)a.high.resize(n);
    for(auto& p:a.high){io(p.first);io(p.second);}
    n=a.wires.size();io(n);
    if(n>e.live_slots.size())throw runtime_error("wire extent");
    vector<RequestId> ids;
    if constexpr(writing){
        for(const auto& p:a.wires)ids.push_back(p.first);
        sort(ids.begin(),ids.end());
    }else a.wires.clear();
    for(uint64_t i=0;i<n;++i){
        RequestId id=0;
        if constexpr(writing)id=ids.at(i);
        io(id);
        if constexpr(!writing){
            if(!e.live_slots.count(id) || !a.wires.emplace(id,Ledger166::Hop{}).second)
                throw runtime_error("wire identity");
        }
        auto& w=a.wires.at(id);
        io(w.resource);io(w.cell);io(w.start);io(w.overlap);
    }
    io(e.watch95);io(e.active95);io(e.overlap95);io(e.residence95);io(e.dispatch95);
    io(e.entered138);io(e.radio138);io(e.tail_checks130);io(e.first_tail130);
    io(e.balance121);io(e.trace168);io(env.latency160);io(env.counts129);io(env.hash129);
    // One load129.unit() for every original arrival, including excluded marks.
    // Restore is allowed only into a freshly attached, unadvanced environment.
    if constexpr(!writing){
        if(f.peek()!=char_traits<char>::eof())throw runtime_error("trailing data");
        env.load129.engine.discard(env.counts129[0]);
        if(a.arrivals!=env.report().arrived || a.pending!=e.risk.state.pending)
            throw runtime_error("broken observer census");
        for(size_t i=0;i<168;++i)
            if(size_t(a.timers[i].active)!=e.resources[i].jobs.size())
                throw runtime_error("broken resource timer");
        e.scan121(false);
    }
}
}

extern "C" FAST_API int rebuild168_observer(void* x,const char* path,int save){
    if(!x || !path)return -1;
    try{
        auto& env=*static_cast<Env*>(x);
        if(save){
            ofstream f(path,ios::binary|ios::trunc);
            observer168(env,f);f.close();if(!f)return -2;
        }else{
            ifstream f(path,ios::binary);
            observer168(env,f);
        }
        return 0;
    }catch(...){return -3;}
}

// Newest closed 900-s interval first. Keep the exact interval deque in RiskClock.
extern "C" FAST_API int rebuild168_state(void* x,double* bins,uint64_t* audit){
    if(!x || !bins || !audit)return -1;
    try{
        auto& env=*static_cast<Env*>(x);
        auto& e=env.engine;
        fill_n(bins,8,0.);
        for(const auto& span:e.risk.spans)for(int k=0;k<8;++k){
            double end=e.now-k*900.;
            bins[k]+=max(0.,min(span.right,end)-max(span.left,end-900.));
        }
        for(int k=0;k<8;++k){
            double end=e.now-900.*k, check=0;
            auto add=[&](double l,double r){check+=max(0.,min(end,r)-max(l,end-900.));};
            for(const auto& p:e.ledger166.high)add(p.first,p.second);
            if(e.ledger166.high_since>=0)add(e.ledger166.high_since,e.now);
            if(abs(check-bins[k])>1e-7)return -3;
        }
        uint64_t h=14695981039346656037ULL;
        auto mix=[&](uint64_t v){h=(h^v)*1099511628211ULL;};
        auto real=[&](double v){uint64_t b;memcpy(&b,&v,8);mix(b);};
        uint64_t cpu=0,wire=0,changed=0;
        for(const auto& q:e.ring_requests)if(q.state==1){
            mix(q.id);mix(q.stage);mix(q.dest);mix(q.src);mix(q.active_res);mix(q.active_job);
            mix(q.frame);mix(q.user);mix(q.access);mix(q.service);real(q.at);
            cpu+=q.active_res<32;wire+=(q.active_res>=32 && q.active_res<136);
            const auto& a=e.profile.frames.at(q.frame);
            const auto& b=e.profile.frames.back();
            for(int j=q.stage;j<LEN[q.service];++j){
                int i=STAGES[START[q.service]+j];
                if(a.work[i]!=b.work[i] || a.input[i]!=b.input[i]){++changed;break;}
            }
        }
        audit[0]=cpu;audit[1]=wire;audit[2]=changed;audit[3]=h;
        for(const auto& r:e.resources){
            mix(r.jobs.size());mix(r.gen);real(r.cap);real(r.last);
            real(r.sum.clock);real(r.sum.weights);real(r.sum.work);
            real(r.sum.clock_err);real(r.sum.weights_err);real(r.sum.work_err);
            for(const auto& j:r.jobs){
                mix(j.owner);mix(j.id);mix(j.hop);real(j.tag);real(j.weight);
                real(r.left(j,e.now-r.last));
            }
        }
        audit[4]=h;
        auto heap=e.heap;
        while(!heap.empty()){
            auto v=heap.top();heap.pop();real(v.at);mix(v.serial);mix(v.type);
            mix(v.idx);mix(v.gen);mix(v.owner);
        }
        audit[5]=h;audit[6]=e.trace168;
        for(const auto& s:e.risk.spans){real(s.left);real(s.right);}
        real(e.risk.state.correction);audit[7]=h;
        audit[8]=env.counts129[0];audit[9]=env.hash129[env.arm129];
        ostringstream rng; rng<<env.load129.engine;
        for(unsigned char v:rng.str())mix(v);
        audit[10]=h;
        return 0;
    }catch(...){return -2;}
}

// Called exactly once after each physical step. No changes to original counters.
extern "C" FAST_API int rebuild171_interval(void* x,double* out,size_t length){
    if(!x || length!=1408)return -1;
    try{
        auto& e=static_cast<simulation::Environment*>(x)->engine;
        auto& a=e.ledger166;
        const long double t=e.now;
        if(t<=a.probe_start)return -2;
        vector<RequestId> ids;
        ids.reserve(a.wires.size());
        for(const auto& kv:a.wires)ids.push_back(kv.first);
        sort(ids.begin(),ids.end());
        for(auto id:ids){
            const auto& h=a.wires.at(id);
            a.probe_all.at(h.cell)+=t-max(a.probe_start,h.start);
        }
        for(int r=32;r<136;r++){
            auto& c=a.timers[r];
            if(c.active==1)a.probe_solo.at(a.probe_xor[r])+=t-max(a.probe_start,c.last);
        }
        for(int i=0;i<704;i++){
            out[i]=double(a.probe_all[i]);
            out[i+704]=double(a.probe_all[i]-a.probe_solo[i]);
        }
        a.probe_start=e.now;
        a.probe_all.fill(0);a.probe_solo.fill(0);
        return 0;
    }catch(...){return -3;}
}
