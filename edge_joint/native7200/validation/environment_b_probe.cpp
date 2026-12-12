// Diagnostic translation unit only. Native API and kernel are byte-identical
// copies in a fresh build directory with the audited candidate scenario.hpp.
#include "native_api.cpp"

namespace {
struct Ledger {
    double* ends;
    int size;
    bool bad;
};
thread_local Ledger ledger{};
struct Split {int save=0,at=0; string path;};
thread_local Split split;
void terminal(int id, double t, int expired) {
    if (id < 0 || id >= ledger.size || ledger.ends[id] != 0.) {
        ledger.bad = true;
        return;
    }
    ledger.ends[id] = expired ? -t : t;
}
}

extern "C" {
// A read-only view at the current event clock. Never settle or reallocate jobs.
FAST_API int eb_observe(void* ptr,double* out,uint8_t* layout) {
    auto& e=*static_cast<Engine*>(ptr);
    for(int k=0;k<28;k++) for(int n=0;n<32;n++) *layout++=e.eligible[k][n];
    for(const auto& r:e.resources){
        double assigned=0.,remaining=0.,served=r.served;
        const double dt=e.now-r.last;
        if(dt < -1.e-8) return -1;
        for(const auto& j:r.jobs){
            const double work=min(j.remaining,max(0.,dt)*j.rate);
            remaining+=j.remaining-work;
            served+=work;
            assigned+=j.rate;
        }
        *out++=r.cap;
        *out++=double(r.jobs.size());
        *out++=assigned;
        *out++=remaining;
        *out++=served;
    }
    return 0;
}
FAST_API void eb_split(int save,int at,const char* path) {
    split={save,at,path};
}
FAST_API double eb_probe(const uint8_t* x) {
    Engine e("A");
    if (fast_set_layout(&e,x)) return -1;
    Input one{0.,0,42,31,0};
    e.add_batch(&one,1);
    e.advance(1.50001);
    return e.periods.at(0).completed_delay_sum;
}
FAST_API int eb_tables(double* p) {
    Engine* e = static_cast<Engine*>(fast_create(0));
    if (!e) return -1;
    for (const auto& r : e->resources) *p++ = r.cap;
    for (int k=0;k<28;k++) {
        *p++ = WORK[k]; *p++ = INPUT[k]; *p++ = OUTPUT[k];
    }
    for (int i=0;i<32;i++) for (int j=0;j<32;j++) {
        *p++ = PATH_TIME[i][j]; *p++ = ROUTE_L[i][j];
        for (int h=0;h<6;h++) *p++ = ROUTE[i][j][h];
    }
    int clock_ok = DEADLINE==1.5 && sizeof(InputRow)==32;
    fast_destroy(e);
    return clock_ok ? 0 : -1;
}

// Each worker owns a separate engine and callback ledger, including the tail.
// out rows: 24 snapshots x 6, resource deltas computed in Python from cumulative
// served work, active, verification errors, cumulative dispatch count.
FAST_API int eb_run(const InputRow* rows, const int* offsets, int periods,
                    const uint8_t* layouts, const float* network, const double* rates,
                    double* ends, double* out, double* scores, double* tail) {
    void* x=fast_create(0);
    if (!x) return -1;
    int result=0;
    ledger={ends,offsets[periods+1],false};
    try {
        auto& e=*static_cast<Engine*>(x);
        if (fast_use_bounded(x) || fast_set_native_s24(x,network,14081,0.f,724))
            throw runtime_error("setup");
        fast_set_s_resource_prior(x,1);
        fast_s_collection(x,0);
        const Split fork=split;
        split={};
        if(fork.at<0 || fork.at>=periods) throw runtime_error("split time");
        int start=0;
        if(fork.at && !fork.save){
            start=fork.at;
            e.restore_checkpoint(fork.path);
            if(e.now!=start*7200. || fast_active(x)!=int(out[316*(start-1)+146]))
                throw runtime_error("split state");
            for(int k=0;k<28;k++) for(int n=0;n<32;n++)
                if(e.eligible[k][n]!=layouts[(start-1)*896+k*32+n])
                    throw runtime_error("split layout");
            out+=316*start;
        }
        fast_set_callbacks(x,nullptr,terminal);
        for (int p=start;p<=periods;p++) {
            if(fork.save && p==fork.at){
                fast_set_callbacks(x,nullptr,nullptr);
                if(ledger.bad) throw runtime_error("prefix terminal");
                e.save_checkpoint(fork.path);
                fast_destroy(x);
                ledger={};
                return 0;
            }
            if (p<periods) {
                const auto* mask = layouts+p*896;
                if (!p || memcmp(mask,mask-896,896)!=0)
                    if (fast_set_layout(x,mask)) throw runtime_error("mask");
                for (int k=0;k<28;k++) for (int n=0;n<32;n++)
                    if (e.eligible[k][n]!=mask[k*32+n]) throw runtime_error("identity");
                if (fast_set_work_rates(x,rates+p*28)) throw runtime_error("rates");
            }
            if (fast_add_arrivals(x,rows+offsets[p],offsets[p+1]-offsets[p]))
                throw runtime_error("input");
            if (p==periods) {
                if (fast_advance(x,p*7200.+1.50001)) throw runtime_error("tail");
                if (fast_verify(x,tail,tail+1)) throw runtime_error("tail conservation");
                tail[2]=fast_active(x);
                break;
            }
            for (int j=1;j<=24;j++) {
                if (fast_advance(x,p*7200.+j*300.)) throw runtime_error("advance");
                fast_aggregate(x,out); out+=6;
            }
            if (e.now!=(p+1)*7200. || fast_verify(x,out,out+1)) throw runtime_error("conservation");
            out+=2;
            *out++=fast_active(x);
            *out++=double(fast_decisions(x));
            for (const auto& r : e.resources) *out++=r.served;
        }
        if (ledger.bad) throw runtime_error("duplicate terminal");
        for (int p=0;p<periods;p++) {
            MacroStats m{};
            double detail[3]{};
            if (fast_score(x,p,&m) || fast_score_detail(x,p,detail)) throw runtime_error("score");
            *scores++=m.arrived; *scores++=m.completed; *scores++=m.timed_out;
            *scores++=m.pending; *scores++=m.mean_penalized_s; *scores++=detail[2];
        }
    } catch (const exception& err) {
        cerr<<"ENV_B probe: "<<err.what()<<endl;
        result=-2;
    } catch (...) {result=-3;}
    ledger={};
    fast_destroy(x);
    return result;
}
}
