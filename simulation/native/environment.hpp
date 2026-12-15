#pragma once
#include "demand.hpp"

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

struct History {
    array<array<uint32_t,rates_per_bin>,history_bins> counts{};
    void start_bin(int64_t index) {counts[index%history_bins].fill(0);}
    void record(const demand::Arrival& a) {
        counts[int64_t(a.time/bin)%history_bins][a.source.access*SERVICE_COUNT+a.service]++;
    }
    void write(double* out,int64_t bins) const {
        fill_n(out,demand_size,numeric_limits<double>::quiet_NaN());
        for(int i=0;i<min<int64_t>(bins,history_bins);++i){
            const auto& row=counts[(bins-1-i)%history_bins];
            for(int j=0;j<rates_per_bin;++j)out[i*rates_per_bin+j]=double(row[j])/bin;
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
    double work=0;
    for(const auto& j:r.jobs) work+=max(0.,j.remaining-j.rate*(time-r.last));
    return work;
}

class Environment {
    uint64_t seed;
    demand::Generator generator;
    History history;
    int window;

    // Time buckets only bound the input buffer. Arrival and completion times
    // retain their original precision and no allocation is reset at a bucket.
    void feed_second(int64_t second,bool tail) {
        if(second%bin==0)history.start_bin(second/bin);
        generator.until(double(second+1),[&](const demand::Arrival& a){
            history.record(a);
            Input row{a.time,a.id,a.source.id,a.source.access,a.service};
            engine.add_batch(&row,1);
        });
        engine.advance(double(second+1),tail?window:0);
        // All submitted rows have t < second+1. At terminal cutoff the engine
        // may stop inside the second and must not accept another step.
        if(engine.now==second+1)engine.pending_arrivals.clear();
    }
public:
    Engine engine;
    explicit Environment(uint64_t seed_,int periods)
        : seed(seed_),generator(seed),window(periods) {
        if(window<=0)throw invalid_argument("expected a positive number of periods");
        engine.use_compact_requests();
    }
    int periods() const {return window;}
    bool done() const {return engine.now>=double(window)*period && engine.settled(window);}
    Score report() const {return score(engine,window);}

    // The caller supplies one complete placement per nonterminal boundary,
    // including any boundary after the last scored arrival.
    void step(const Layout& matrix) {
        if(done() || fmod(engine.now,period)!=0)throw logic_error("not a decision boundary");
        engine.set_layout(matrix);
        const int64_t start=int64_t(engine.now);
        const bool tail=start>=int64_t(window)*period;
        for(int64_t t=start;t<start+period;++t){
            feed_second(t,tail);
            if(tail && done())break;
        }
    }

    // Most recent bins first, then previous layout, CPU, in-flight CPU, links.
    // NaN means absent history/old matrix, never a valid demand measurement.
    int observe(double* out,size_t length) const {
        if(!out || length!=observation_size || done() || fmod(engine.now,period)!=0)
            throw invalid_argument("invalid observation buffer or boundary");
        const int64_t bins=int64_t(engine.now/bin);
        history.write(out,bins);
        out+=demand_size;
        for(const auto& row:engine.eligible)
            for(auto bit:row)*out++=engine.layout_ready?double(bit):numeric_limits<double>::quiet_NaN();
        for(int v=0;v<32;++v)*out++=remaining(engine.resources[v],engine.now)/CPU[v];
        for(int v=0;v<32;++v)*out++=max(0.,engine.inflight_cpu_work[v])/CPU[v];
        for(int e=0;e<104;++e)*out++=remaining(engine.resources[32+e],engine.now)/BANDWIDTH[e];
        return int(min<int64_t>(bins,history_bins));
    }

    // Boundary recovery replays only the exogenous generator, never the queues.
    // The companion metadata binds the seed/window to the physical snapshot.
    void save(const string& file) {
        if(done() || fmod(engine.now,period)!=0)throw logic_error("save at a live boundary");
        engine.save_checkpoint(file);
        ofstream meta(file+".demand");
        meta<<"REBUILD03 "<<seed<<" "<<window<<" "<<int64_t(engine.now)<<"\n";
        meta.close();
        if(!meta)throw runtime_error("writing demand metadata failed");
    }
    void restore(const string& file) {
        if(engine.now!=0 || engine.layout_ready)throw logic_error("restore into fresh environment");
        ifstream meta(file+".demand");
        string tag;
        uint64_t saved_seed;
        int saved_window;
        int64_t end;
        if(!(meta>>tag>>saved_seed>>saved_window>>end) || tag!="REBUILD03" ||
           saved_seed!=seed || saved_window!=window || end<0 || end%period!=0)
            throw runtime_error("incompatible demand metadata");
        engine.restore_checkpoint(file);
        if(engine.now!=end || !engine.compact_requests || !engine.pending_arrivals.empty())
            throw runtime_error("incompatible physical checkpoint");
        for(int64_t t=0;t<end;t+=bin){
            history.start_bin(t/bin);
            generator.until(double(t+bin),[&](const demand::Arrival& a){history.record(a);});
        }
    }
};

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
    while(!env.done()){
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
