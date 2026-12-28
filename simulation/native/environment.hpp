#pragma once
#include "demand.hpp"
#include <unordered_set>
#ifdef AGENTD174
#include <memory>
#include <mutex>
#endif

// This header follows the Engine definition in native_exact.cpp. Both the
// command line driver and native_api.cpp use this one boundary implementation.
namespace simulation {
constexpr int period=7200;
constexpr int bin=900;
constexpr int history_bins=24;
constexpr int rates_per_bin=32*SERVICE_COUNT;
constexpr int demand_size=history_bins*rates_per_bin;
constexpr int observation_size=demand_size+LAYOUT_SIZE+32+32+104;
static_assert(observation_size==7016);
constexpr int extended_size=observation_size+demand_size;
static_assert(extended_size==13160);

struct History {
    array<array<uint32_t,rates_per_bin>,history_bins> counts{};
    array<array<double,rates_per_bin>,history_bins> area{};
    int64_t current=0;
    void start_bin(int64_t index) {
        current=index;
        counts[index%history_bins].fill(0);
        area[index%history_bins].fill(0.);
    }
    // Every request contributes its residence in this bin exactly once:
    // on completion, or while still live at the right boundary.
    void account(const Req& r,double end) {
        area[current%history_bins][r.access*SERVICE_COUNT+r.service]+=
            end-max(r.at,double(current*bin));
    }
    void close_bin(const vector<Req>& requests) {
        for(const auto& r:requests)
            if(r.state==1)account(r,double((current+1)*bin));
    }
    void record(const Input& a) {
        counts[int64_t(a.t/bin)%history_bins][a.access*SERVICE_COUNT+a.service]++;
    }
    void write(double* out,int64_t bins) const {
        fill_n(out,demand_size,numeric_limits<double>::quiet_NaN());
        for(int i=0;i<min<int64_t>(bins,history_bins);++i){
            const auto& row=counts[(bins-1-i)%history_bins];
            for(int j=0;j<rates_per_bin;++j)out[i*rates_per_bin+j]=double(row[j])/bin;
        }
    }
    void write_occupancy(double* out,int64_t bins) const {
        fill_n(out,demand_size,numeric_limits<double>::quiet_NaN());
        for(int i=0;i<min<int64_t>(bins,history_bins);++i){
            const auto& row=area[(bins-1-i)%history_bins];
            for(double total:row)*out++=total/bin;
        }
    }
};

struct Score {
    int64_t arrived=0,completed=0;
    double delay=0,age=0;
    double area() const {return delay+age;}
    int64_t pending() const {return arrived-completed;}
};

inline Score score(const Engine& engine,int cohorts) {
    Score s;
    for(int p=0;p<cohorts && p<int(engine.periods.size());++p){
        const auto& batch=engine.periods[p];
        if(batch.timed_out)throw logic_error("unexpected timeout");
        s.arrived+=batch.arrived;
        s.completed+=batch.done;
        s.delay+=batch.completed_delay_sum;
    }
    const auto& records=engine.compact_requests?engine.ring_requests:engine.requests;
    int64_t active=0;
    for(const auto& q:records)if(q.state==1 && q.at<double(cohorts)*period){
        s.age+=engine.now-q.at;
        ++active;
    }
    if(active!=s.pending())throw logic_error("request conservation failed");
    return s;
}

inline double remaining(const Resource& r,double time) {
    return r.backlog(time-r.last);
}

// Only scored arrivals enter these counters, including their completions
// during natural settlement. No statistics feed back into scheduling.
struct Cohort {
#if defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
    array<uint64_t,4*SERVICE_COUNT> opportunities{}, admitted{};
    uint64_t sources=14695981039346656037ULL;
#endif
#ifdef REBUILD25_ACCEPTANCE
    array<double,4> elapsed{}; // wireless, first wired path, later wired paths, CPU
#endif
    int64_t next_id=0, peak=0;
    uint64_t marks=0, fingerprint=14695981039346656037ULL;
    array<int64_t,SERVICE_COUNT> arrivals{}, completions{};
    array<double,SERVICE_COUNT> delays{}, longest{};
};

#ifdef REBUILD160_LATENCY_AUDIT
// Evaluation-only storage, deliberately outside the serialized Cohort/Engine.
// Classify the already-completed latency by IEEE-754 bits, without logarithms,
// allocation, RNG calls or any write to a physical/scheduling state variable.
struct LatencyHistogram160 {
    static_assert(sizeof(double)==8 && numeric_limits<double>::is_iec559,
                  "latency audit requires IEEE-754 binary64");
    static constexpr int mantissa_bits=10, min_exponent=-20, max_exponent=24;
    static constexpr int bins=(max_exponent-min_exponent+1)*(1<<mantissa_bits)+2;
    array<uint64_t,SERVICE_COUNT*bins> counts{};
    uint64_t updates=0,invalid=0;
    static int bucket(double seconds) noexcept {
        uint64_t bits=0;
        memcpy(&bits,&seconds,sizeof(bits));
        const int exponent=int((bits>>52)&0x7ff);
        if((bits>>63) || exponent==0x7ff)return -1;
        if(exponent<1023+min_exponent)return 0;
        if(exponent>1023+max_exponent)return bins-1;
        return 1+(exponent-1023-min_exponent)*(1<<mantissa_bits)
                 +int((bits>>(52-mantissa_bits))&((1<<mantissa_bits)-1));
    }
    void record(int service,double seconds) noexcept {
        ++updates;
        const int b=bucket(seconds);
        if(service<0 || service>=SERVICE_COUNT || b<0){++invalid;return;}
        ++counts[service*bins+b];
    }
};
#endif

#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
// A fork shares at most two periods of EXTERNAL inputs, never a queue, state
// observation or scheduling result. Either lane may run first or be abandoned.
// Both generators receive their own exact end state so a checkpoint, nested
// fork, or continuation without a partner consumes the original random stream.
struct PairedArrivals174 {
    struct Block {
        demand::Generator after;
        vector<Input> rows;
        array<size_t,period+1> offsets{};
        Block(const demand::Generator& before,int64_t start) : after(before) {
            rows.reserve(900000);
            for(int t=0;t<period;++t){
                after.until(double(start+t+1),[&](const demand::Arrival& a){
                    rows.push_back({a.time,a.id,a.source.id,a.source.access,a.service});
                });
                offsets[t+1]=rows.size();
            }
        }
    };
    int64_t begin;
    mutex lock;
    array<shared_ptr<const Block>,2> cache;
    explicit PairedArrivals174(int64_t t):begin(t){}
    shared_ptr<const Block> read(const demand::Generator& source,int64_t t) {
        const int64_t k=(t-begin)/period;
        if(k<0 || k>=2)return {};
        lock_guard<mutex> guard(lock);
        if(!cache[k])cache[k]=make_shared<Block>(source,t);
        return cache[k];
    }
};
#endif

class Environment {
    uint64_t seed;
    demand::Generator generator;
    History history;
    int window;
#ifndef REBUILD51_OPEN
    unordered_set<int64_t> busy;
#endif
    Cohort cohort;
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
    shared_ptr<PairedArrivals174> tape174;
    shared_ptr<const PairedArrivals174::Block> block174;
#endif
#ifdef AGENTD173
    array<double,136> busy_start173{};
    bool feedback_ready173=false;
#endif

    bool generate(Input& x) {
#ifdef AGENTD181
        if(scenario179&1)change181::remap(seed,x.t,int(x.user),x.access,x.service);
#elif defined(AGENTD179)
        // Exogenous, policy-independent mark changes. Device types and sites
        // stay fixed. A human's assigned subset stays fixed across requests.
        if((scenario179==1 || scenario179==3) && x.service<5){
            const uint64_t key=Engine::Feedback175::mix(seed ^ uint64_t(x.user));
            if(key%5==0){
                const int region=int((seed+uint64_t(x.t/(6.*period)))%4);
                x.access=8*region+x.access%8;
            }
            if(Engine::Feedback175::mix(key^0xd39f2591ULL)%4==0)x.service=(x.service+1)%5;
        }
#endif
#ifdef REBUILD129_LOAD
        // Draw once per original arrival, independently of demand and policy.
        // Audit all three nested streams up to this exact physical instant.
        const double draw=load129.unit()*122.25;
        const int last=draw<50 ? 2 : (draw<80 ? 1 : 0);
        uint64_t raw_time;
        memcpy(&raw_time,&x.t,sizeof(raw_time));
        for(int k=0;k<=last;++k){
            ++counts129[k];
            auto& hash=hash129[k];
            hash=(hash^raw_time)*1099511628211ULL;
            hash=(hash^uint64_t(x.user*256+x.access*8+x.service))*1099511628211ULL;
        }
        if(last<arm129)return false;
#endif
        // Engine event order puts same-time completions first.
        // Open traffic admits every mark, including during settlement.
        const bool scored=x.t<double(window)*period;
        if(scored){
            uint64_t bits;
            memcpy(&bits,&x.t,sizeof(bits));
            ++cohort.marks;
#if defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
            ++cohort.opportunities[x.access/8*SERVICE_COUNT+x.service];
            cohort.sources=(cohort.sources^bits)*1099511628211ULL;
            cohort.sources=(cohort.sources^uint64_t(x.user*32+x.access))*1099511628211ULL;
#endif
            cohort.fingerprint=(cohort.fingerprint^bits)*1099511628211ULL;
            cohort.fingerprint=(cohort.fingerprint^uint64_t(x.user*256+x.access*8+x.service))*1099511628211ULL;
        }
#ifndef REBUILD51_OPEN
        if(!busy.insert(x.user).second)return false;
#endif
        x.id=cohort.next_id++;
        history.record(x);
        if(scored){
            ++cohort.arrivals[x.service];
#ifdef REBUILD58
            ++engine.risk.state.pending;
#endif
#if defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
            ++cohort.admitted[x.access/8*SERVICE_COUNT+x.service];
#endif
#ifdef REBUILD51_OPEN
            cohort.peak=max(cohort.peak,cohort.next_id-int64_t(engine.stats.completed));
#else
            cohort.peak=max(cohort.peak,int64_t(busy.size()));
#endif
        }
        return true;
    }
    void complete(const Req& r) {
#ifndef REBUILD51_OPEN
        if(!busy.erase(r.user))throw logic_error("source completed twice");
#endif
        history.account(r,r.finish);
        if(r.at>=double(window)*period)return;
        ++cohort.completions[r.service];
#ifdef REBUILD58
        --engine.risk.state.pending;
#endif
#ifdef REBUILD25_ACCEPTANCE
        for(int k=0;k<4;++k)cohort.elapsed[k]+=r.elapsed[k];
#endif
        cohort.delays[r.service]+=r.finish-r.at;
        cohort.longest[r.service]=max(cohort.longest[r.service],r.finish-r.at);
#ifdef REBUILD160_LATENCY_AUDIT
        latency160.record(r.service,r.finish-r.at);
#endif
    }

    // Time buckets only bound the input buffer. Arrival and completion times
    // retain their original precision and no allocation is reset at a bucket.
    void feed_second(int64_t second,bool tail) {
        if(second%bin==0)history.start_bin(second/bin);
#ifdef AGENTD181_FINITE
        // A predefined finite arrival stream. Keep every queued job, route,
        // processor share, and the last resource frame until all work exits.
        if(!tail){
#endif
#ifdef REBUILD93_AUDIT
        // Diagnostic build only. Keep clock and id slots sorted. Permute complete
        // user/AP/service marks, never the generator or its random streams.
        vector<Input> arrivals93;
#endif
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
        if(block174){
            const int t=int(second%period);
            const auto first=block174->offsets[t], count=block174->offsets[t+1]-first;
            if(count)engine.add_batch(block174->rows.data()+first,int(count));
        }else
#endif
        generator.until(double(second+1),[&](const demand::Arrival& a){
            Input row{a.time,a.id,a.source.id,a.source.access,a.service};
#ifdef REBUILD93_AUDIT
            arrivals93.push_back(row);
#else
            engine.add_batch(&row,1);
#endif
        });
#ifdef REBUILD93_AUDIT
        auto marks93=arrivals93;
        if(permute93)std::shuffle(marks93.begin(),marks93.end(),order93);
        for(size_t i=0;i<marks93.size();++i){
            Input row=marks93[i];
            row.t=arrivals93[i].t;
            row.id=arrivals93[i].id;
            engine.add_batch(&row,1);
        }
#endif
#ifdef AGENTD181_FINITE
        }
#endif
        engine.advance(double(second+1),tail?window:0);
        // All submitted rows have t < second+1. At terminal cutoff the engine
        // may stop inside the second and must not accept another step.
        if(engine.now==second+1){
#ifdef REBUILD93_AUDIT
            if(second<period && (second+1)%60==0){
                const auto s=score(engine,window);
                samples93.push_back({double(s.arrived),engine.risk.state.area,double(s.pending()),s.age});
            }
#endif
            if((second+1)%bin==0)history.close_bin(engine.ring_requests);
            engine.pending_arrivals.clear();
        }
    }
public:
#ifdef REBUILD129_LOAD
    demand::Random load129{seed^0xa133c9184029751dULL};
    int arm129=0;
    array<uint64_t,3> counts129{};
    array<uint64_t,3> hash129{14695981039346656037ULL,14695981039346656037ULL,14695981039346656037ULL};
#endif
#ifdef REBUILD93_AUDIT
    bool permute93=false;
    std::mt19937_64 order93;
    vector<array<double,4>> samples93;
#endif
    Engine engine;
#ifdef REBUILD160_LATENCY_AUDIT
    LatencyHistogram160 latency160;
#endif
#ifdef AGENTD179
    int scenario179=0;
    void configure179(int scenario) {
#ifdef AGENTD181
        if(scenario<0 || scenario>7 || engine.now!=0. || engine.layout_ready)
            throw logic_error("invalid 181 initial scene");
        scenario179=scenario;
        generator.burst179=false;
        engine.profile.alternate179=false;
        engine.profile.change181_mode=scenario;
#else
        if(scenario<0 || scenario>3 || engine.now!=0. || engine.layout_ready)
            throw logic_error("scenario must be fixed at initialization");
        scenario179=scenario;
        generator.burst179=scenario==3;
        engine.profile.alternate179=scenario>=2;
#endif
        engine.initialize_resources(seed);
    }
    void shorten179(int endpoint) {
        // Never rewind, extend, or touch any frame already in progress.
        if(endpoint>window || endpoint<=0 || engine.now>=double(endpoint)*period ||
           fmod(engine.now,period)!=0 || stopped())
            throw logic_error("invalid crop of live cohort");
        window=endpoint;
        engine.scored_periods=endpoint;
    }
#endif
#ifdef REBUILD138_AUDIT
    explicit Environment(uint64_t seed_,int periods):Environment(seed_,periods,seed_) {}
    Environment(uint64_t seed_,int periods,uint64_t demand_seed)
        : seed(seed_),generator(demand_seed),window(periods) {
#else
    explicit Environment(uint64_t seed_,int periods)
        : seed(seed_),generator(seed),window(periods) {
#endif
        if(window<=0)throw invalid_argument("expected a positive number of periods");
#ifdef AGENTD173
        engine.scored_periods=window;
#endif
        engine.use_compact_requests();
#ifdef REBUILD30_ACCEPTANCE
        engine.initialize_resources(seed);
#endif
        engine.on_opportunity=[this](Input& x){return generate(x);};
        engine.on_completion=[this](const Req& q){complete(q);};
    }
#ifdef AGENTD174
    // Rebind callbacks after the value copy. No queues, random engines or
    // mutable history buffers are shared by the two physical trajectories.
    Environment(const Environment& src)
        : seed(src.seed),generator(src.generator),history(src.history),
          window(src.window),cohort(src.cohort),engine(src.engine) {
        if(src.stopped() || fmod(engine.now,period)!=0 ||
           !engine.pending_arrivals.empty() || engine.scheduler_callback ||
           engine.terminal_callback)throw logic_error("fork requires a live P3 boundary");
#ifdef AGENTD179
        latency160=src.latency160;
        scenario179=src.scenario179;
#endif
        engine.on_opportunity=[this](Input& x){return generate(x);};
        engine.on_completion=[this](const Req& q){complete(q);};
    }
    void share_inputs174(Environment& child) {
#ifndef AGENTD174_REFERENCE
        tape174=child.tape174=make_shared<PairedArrivals174>(int64_t(engine.now));
#else
        (void)child;
#endif
    }
#else
    Environment(const Environment&)=delete;
#endif
    Environment& operator=(const Environment&)=delete;
    const Cohort& metrics() const {return cohort;}
#if defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
    const auto& joint_metrics() const {return generator.joint_metrics();}
#endif
    int periods() const {return window;}
    bool done() const {return engine.now>=double(window)*period && engine.settled(window);}
    bool stopped() const {
#ifdef REBUILD58
        return engine.risk.state.reason!=0 || done();
#else
        return done();
#endif
    }
    Score report() const {return score(engine,window);}

    // The caller supplies one complete placement per nonterminal boundary,
    // including any boundary after the last scored arrival.
    void step(const Layout& matrix) {
        if(stopped() || fmod(engine.now,period)!=0)throw logic_error("not a decision boundary");
#ifdef REBUILD51_OPEN
        if(engine.now>=double(window)*period && matrix!=engine.eligible)
            throw logic_error("settlement requires the final layout");
#endif
        engine.set_layout(matrix);
#ifdef AGENTD173
        feedback_ready173=false;
        engine.dispatch173.fill(0.);
        engine.link_mbit173.fill(0.);
        for(int i=0;i<136;++i)busy_start173[i]=engine.busy173(i);
#endif
        const int64_t start=int64_t(engine.now);
        const bool tail=start>=int64_t(window)*period;
#ifdef AGENTD174
        // During settlement accumulate the scored fragments of the last
        // deployment, leaving its 7200-second feedback snapshot separate.
        if(!tail)engine.dwell174.fill(0.);
        engine.period_start174=double(start);
#ifdef AGENTD175
        if(!tail)engine.start175(seed,start);
#endif
#ifndef AGENTD174_REFERENCE
        if(!tail && tape174)block174=tape174->read(generator,start);
#endif
#endif
        for(int64_t t=start;t<start+period;++t){
            feed_second(t,tail);
#ifdef REBUILD58
            if(engine.risk.state.reason)return;
#endif
            if(tail && done())break;
        }
#ifdef AGENTD174
        for(const auto& q:engine.ring_requests)if(q.state==1)
            engine.charge174(q,q.active_res);
#ifdef AGENTD175
        if(!tail)engine.finish175();
#endif
#ifndef AGENTD174_REFERENCE
        if(block174){
            generator=block174->after;
            block174.reset();
        }
        if(tape174 && (engine.now>=tape174->begin+2*period || tail))
            tape174.reset();
#endif
#endif
#ifdef REBUILD30_ACCEPTANCE
        // Expose the new budget before observe(). Settlement keeps the last
        // scored frame, while unscored background traffic continues as usual.
        if(engine.now<double(window)*period)engine.change_resources();
#endif
#ifdef AGENTD173
        feedback_ready173=true;
#endif
    }

    void write_remaining(double* out) const {
        for(int v=0;v<32;++v)*out++=remaining(engine.resources[v],engine.now)/engine.resources[v].cap;
        for(int v=0;v<32;++v)*out++=max(0.,engine.inflight_cpu_work[v])/engine.resources[v].cap;
        for(int e=0;e<104;++e)*out++=remaining(engine.resources[32+e],engine.now)/engine.resources[32+e].cap;
    }

#ifdef AGENTD173
    // Read after a successful step, before the next step. Reads are idempotent.
    int feedback173(double* out,size_t length) const {
        constexpr size_t width=STAGE_COUNT*(32+104)+136+168;
        static_assert(width==3296);
        if(!out || length!=width || !feedback_ready173)return -1;
        out=copy(engine.dispatch173.begin(),engine.dispatch173.end(),out);
        out=copy(engine.link_mbit173.begin(),engine.link_mbit173.end(),out);
        for(int i=0;i<136;++i)*out++=engine.busy173(i)-busy_start173[i];
        write_remaining(out);
        return 0;
    }
#endif

    // Most recent bins first, then previous layout, CPU, in-flight CPU, links.
    // NaN means absent history/old matrix, never a valid demand measurement.
    int observe(double* out,size_t length) const {
        if(!out || length!=observation_size || stopped() || fmod(engine.now,period)!=0)
            throw invalid_argument("invalid observation buffer or boundary");
        const int64_t bins=int64_t(engine.now/bin);
        history.write(out,bins);
        out+=demand_size;
        for(const auto& row:engine.eligible)
            for(auto bit:row)*out++=engine.layout_ready?double(bit):numeric_limits<double>::quiet_NaN();
        write_remaining(out);
        return int(min<int64_t>(bins,history_bins));
    }

    // The old observation stays a byte-for-byte prefix. The new interface
    // appends the mean number in flight for the same completed time bins.
    int observe_extended(double* out,size_t length) const {
        if(length!=extended_size)throw invalid_argument("invalid REBUILD10 buffer");
        int valid=observe(out,observation_size);
        history.write_occupancy(out+observation_size,int64_t(engine.now/bin));
        return valid;
    }

    // Save endogenous history independently of the exogenous generator.
    // The companion metadata binds the seed/window to the physical snapshot.
    void save(const string& file) {
        if(stopped() || fmod(engine.now,period)!=0)throw logic_error("save at a live boundary");
        engine.save_checkpoint(file);
        ofstream meta(file+".demand",ios::binary);
        meta<<Engine::snapshot_tag<<" "<<seed<<" "<<window<<" "<<int64_t(engine.now);
#ifdef AGENTD179
        meta<<" "<<scenario179;
#endif
        meta<<"\n";
        Engine::write_pod(meta,history);
        Engine::write_pod(meta,cohort);
#ifdef AGENTD179
        Engine::write_pod(meta,latency160);
#endif
#ifdef AGENTD174
        demand::DemandSnapshot174{nullptr,&meta}.transfer(generator,engine.now);
#endif
#ifdef REBUILD58
        Engine::write_pod(meta,engine.risk.state);
        Engine::write_vector(meta,vector<RiskClock::Interval>(engine.risk.spans.begin(),engine.risk.spans.end()));
#endif
        meta.close();
        if(!meta)throw runtime_error("writing demand metadata failed");
    }
    void restore(const string& file) {
        if(engine.now!=0 || engine.layout_ready)throw logic_error("restore into fresh environment");
        ifstream meta(file+".demand",ios::binary);
        string tag;
        uint64_t saved_seed;
        int saved_window;
        int64_t end;
        if(!(meta>>tag>>saved_seed>>saved_window>>end) || tag!=Engine::snapshot_tag ||
#ifdef AGENTD179
           meta.get()!=' ' || meta.get()!='0'+scenario179 ||
#endif
           saved_seed!=seed || saved_window!=window || end<0 || end%period!=0 || meta.get()!='\n')
            throw runtime_error("incompatible demand metadata");
        Engine::read_pod(meta,history);
        Engine::read_pod(meta,cohort);
#ifdef AGENTD179
        Engine::read_pod(meta,latency160);
        if(latency160.invalid ||
           latency160.updates!=accumulate(cohort.completions.begin(),cohort.completions.end(),uint64_t(0)))
            throw runtime_error("latency snapshot mismatch");
#endif
#ifdef AGENTD174
        demand::DemandSnapshot174{&meta,nullptr}.transfer(generator,double(end));
#endif
#ifdef REBUILD58
        Engine::read_pod(meta,engine.risk.state);
        vector<RiskClock::Interval> spans;
        Engine::read_vector(meta,spans,cohort.next_id);
        engine.risk.spans.assign(spans.begin(),spans.end());
#endif
        engine.restore_checkpoint(file);
#ifdef REBUILD58
        const auto& risk=engine.risk.state;
        if(risk.time!=engine.now || risk.reason || risk.pending!=report().pending() ||
           abs(risk.area-report().area())>1e-7*max(1.,risk.area))
            throw runtime_error("risk snapshot mismatch");
#endif
        if(engine.now!=end || !engine.compact_requests || !engine.pending_arrivals.empty())
            throw runtime_error("incompatible physical checkpoint");
#ifdef REBUILD51_OPEN
        const auto active=engine.live_slots.size();
        if(cohort.opportunities!=cohort.admitted || cohort.marks!=uint64_t(report().arrived))
            throw runtime_error("open demand checkpoint mismatch");
#else
        for(const auto& q:engine.ring_requests)
            if(q.state==1 && !busy.insert(q.user).second)throw runtime_error("duplicate busy source");
        const auto active=busy.size();
#endif
        if(cohort.next_id!=int64_t(engine.stats.completed+active) ||
           accumulate(cohort.arrivals.begin(),cohort.arrivals.end(),int64_t{})!=report().arrived)
            throw runtime_error("inconsistent demand checkpoint");
#ifndef AGENTD174
        generator.until(double(end),[](const demand::Arrival&){});
#endif
    }
};

template<class Values>
void json_array(ostream& out,const Values& values) {
    out<<'[';
    for(size_t i=0;i<values.size();++i){if(i)out<<',';out<<values[i];}
    out<<']';
}

// Include service since last settlement without touching the event queue.
inline double max_utilization(const Engine& engine,int first,int end) {
    double peak=0;
    for(int i=first;i<end;++i){
        const auto& r=engine.resources[i];
        double served=r.served;
#ifdef REBUILD60
        if(!r.jobs.empty())served+=r.cap*(engine.now-r.last);
#else
        for(const auto& j:r.jobs)served+=min(j.remaining,j.rate*(engine.now-r.last));
#endif
        peak=max(peak,served/(engine.now*r.cap));
    }
    return peak;
}

// Static externally supplied layout for environment verification only.
inline int run_environment(uint64_t seed,int periods,int tail_budget,const string& matrix,
                           const string& output,const string& resume) {
    if(tail_budget<0 || output.empty())throw invalid_argument("invalid tail budget or output");
    Environment env(seed,periods);
    const Layout fixed=read_matrix(matrix);
    if(!resume.empty())env.restore(resume);
    ofstream out(output);
    if(!out)throw runtime_error("cannot write report");
    int tail_steps=0;
    while(!env.stopped()){
        bool tail=env.engine.now>=double(periods)*period;
        if(tail && tail_steps++>=tail_budget)break;
        const double before=env.report().area();
        env.step(fixed);
        const Score s=env.report();
        out<<setprecision(17)<<"{\"seed\":"<<seed<<",\"time_s\":"<<env.engine.now
           <<",\"arrived\":"<<s.arrived<<",\"completed\":"<<s.completed
           <<",\"pending\":"<<s.pending()<<",\"delay_sum_s\":"<<s.delay
           <<",\"unfinished_age_s\":"<<s.age<<",\"step_area_s\":"<<s.area()-before
           <<",\"mean_s\":";
        if(env.done() && s.arrived)out<<s.delay/s.arrived;else out<<"null";
        const auto& c=env.metrics();
        out<<",\"marks\":"<<c.marks<<",\"fingerprint\":\""<<c.fingerprint
           <<"\",\"peak\":"<<c.peak<<",\"cpu_max\":"<<max_utilization(env.engine,0,32)
           <<",\"link_max\":"<<max_utilization(env.engine,32,136);
        out<<",\"by_service\":";json_array(out,c.arrivals);
        out<<",\"done_by_service\":";json_array(out,c.completions);
        out<<",\"delay_by_service\":";json_array(out,c.delays);
        out<<",\"max_by_service\":";json_array(out,c.longest);
        out<<"}\n";
        out.flush();
        if(!out)throw runtime_error("report write failed");
    }
    if(!env.done()){
        env.save(output+".state");
        cerr<<"Unsettled cohort: saved boundary for continuation\n";
        return 4;
    }
    return 0;
}
} // namespace simulation
