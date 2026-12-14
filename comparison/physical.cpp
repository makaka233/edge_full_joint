// Same CPU, transport and completion semantics as the training library.
#define PLACEMENT_DIAGNOSTICS
#include "../simulation/native/native_api.cpp"

// Comparison only. Estimate dispatch to each eligible host from the existing
// 24 observable features. Network transfer and CPU backlog can overlap.
extern "C" FAST_API int load_aware(int,double,int,const float *obs,const unsigned char *mask) {
    int best=-1;
    double score=numeric_limits<double>::infinity();
    for(int n=0;n<32;n++) if(mask[n]){
        const float *f=obs+24*n;
        double cpu=expm1(f[16])+expm1(f[17]);
        double route=f[5]+expm1(f[18]);
        double service=(2.*f[8])/(20.*f[0]);
        double value=max(cpu,route)+service+.45*expm1(f[22]);
        if(value<score){best=n;score=value;}
    }
    return best;
}

extern "C" FAST_API void diagnostic_load_aware(void *handle) {
    fast_use_callback24(handle,1);
    fast_set_callbacks(handle,load_aware,nullptr);
}

// D05. Keep the completion observer on the calling thread. The worker owns
// one live engine at a time and unbinds its output before closing the trial.
static thread_local double *observed_finish = nullptr;
static thread_local int observed_size = 0;
extern "C" FAST_API void observe_buffer(double *dest, int size) {
    observed_finish=dest;
    observed_size=size;
}
extern "C" FAST_API void observe_finish(int owner, double when, int cancelled) {
    if(owner>=0 && owner<observed_size)
        observed_finish[owner]=cancelled ? -1. : when;
}

// Offered work up to this boundary. Reading counters never settles a live job.
extern "C" FAST_API void diagnostic_load(void *handle, double *load) {
    const auto &e=*static_cast<Engine*>(handle);
    for(int i=0;i<168;i++) {
        const auto &r=e.resources[i];
        load[i]=r.submitted/(r.cap*e.now);
    }
}

extern "C" FAST_API int diagnostic_rows(void *handle, int start, int end, double *rows) {
    auto &e=*static_cast<Engine*>(handle);
    if(start<0 || end>int(e.requests.size())) return -1;
    for(int i=start;i<end;i++,rows+=6) {
        const auto &q=e.requests[i];
        rows[0]=q.state;
        rows[1]=q.finish-q.at;
        copy(q.elapsed,q.elapsed+4,rows+2);
    }
    return 0;
}

// Completed cohort only. Index by access region and the actual service stage.
extern "C" FAST_API int diagnostic_stages(void *handle, int end, double *rows) {
    const auto &e=*static_cast<Engine*>(handle);
    if(end<0 || end>int(e.requests.size())) return -1;
    for(int i=0;i<end;i++) {
        const auto &q=e.requests[i];
        if(q.state!=2) continue;
        int region=q.access/8;
        for(int j=0;j<LEN[q.service];j++){
            int k=STAGES[START[q.service]+j], host=q.host[j];
            double *p=rows+(region*28+k)*5;
            p[0]++;
            p[1]+=1000*q.cpu_seconds[j];
            p[2]+=1000*q.wired_seconds[j];
            p[3]+=host/8!=region;
            p[4]+=1000*WORK[k]/CPU[host];
        }
    }
    return 0;
}

namespace placement {
using Mask=array<array<unsigned char,32>,28>;
struct Demand {double t; int src,svc;};
struct Budget {
    double ram[32],ssd[32],m[28],s[28];
};

// Cheap ranking only: project CPU busy times and idle path times on independent
// planning draws. Never used for validation, for dispatch, or to estimate gains.
// Packed forecast: renewal probability, log sd, number of past snapshots,
// ten nominal rates and one row of observed rates per snapshot.
double capacity_shortfall(const Mask &x,const double *rates,double *bounds=nullptr) {
    const double p=rates[0],sd=rates[1];
    const int periods=int(rates[2]);
    auto cdf=[](double z){return .5*erfc(-z/sqrt(2.));};
    double lost=0., total=0.;
    for(int s=0;s<10;s++) {
        double limit=numeric_limits<double>::infinity();
        for(int subset=1;subset<(1<<LEN[s]);subset++) {
            unsigned char hosts[32]{};
            double work=0.,supply=0.;
            for(int j=0;j<LEN[s];j++) if(subset&(1<<j)) {
                const int k=STAGES[START[s]+j];
                work+=WORK[k];
                for(int n=0;n<32;n++) hosts[n]|=x[k][n];
            }
            for(int n=0;n<32;n++) supply+=hosts[n]*CPU[n];
            limit=min(limit,supply/work);
        }
        if(bounds) bounds[s]=limit;
        const double mean=rates[3+s];
        double d=log(mean/limit)/sd-.5*sd;
        lost+=p*max(0.,mean*cdf(d+sd)-limit*cdf(d));
        total+=p*mean;
        for(int j=0;j<periods;j++) {
            double recent=rates[13+10*j+s];
            lost+=(1-p)*max(0.,recent-limit)/periods;
            total+=(1-p)*recent/periods;
        }
    }
    // Preserve the old offline ranking coefficient. No effect on the engine or Reward.
    constexpr double planning_scale_seconds=1.5;
    return total>0 ? planning_scale_seconds*lost/total : 0.;
}

double cost(const Mask &x,const Demand *data,int count,const double *rates) {
    int ids[28][32], sizes[28]{};
    double next[28][32]{};
    for(int k=0;k<28;k++)
        for(int n=0;n<32;n++) if(x[k][n]) ids[k][sizes[k]++]=n;
    for(int s=0;s<10;s++) {
        int last=START[s]+LEN[s]-1;
        for(int k=last-1;k>=START[s];--k)
            for(int a=0;a<sizes[k];a++) {
                int n=ids[k][a]; double v=1e10;
                for(int b=0;b<sizes[k+1];b++) {
                    int m=ids[k+1][b];
                    v=min(v,INPUT[k+1]*PATH_TIME[n][m]+WORK[k+1]/CPU[m]);
                }
                next[k][n]=.45*v;
            }
    }
    double busy[32]{},total=0;
    for(int i=0;i<count;i++) {
        auto [at,src,s]=data[i];
        if(i==0 || at<data[i-1].t) fill(busy,busy+32,0.);
        double t=at;
        for(int k=START[s];k<START[s]+LEN[s];k++) {
            double best=1e20,end=0;
            int pick=-1;
            for(int j=0;j<sizes[k];j++) {
                int n=ids[k][j];
                double finish=max(t+INPUT[k]*PATH_TIME[src][n],busy[n])+WORK[k]/CPU[n];
                double val=finish+next[k][n];
                if(val<best) {best=val;pick=n;end=finish;}
            }
            busy[pick]=t=end;
            src=pick;
        }
        total+=t-at;
    }
    return total/count+(rates ? capacity_shortfall(x,rates) : 0.);
}

bool mutate(Mask &x,const Budget &b,mt19937 &g,bool whole) {
    int svc=int(g()%10),lo=START[svc],hi=lo+LEN[svc];
    if(!whole && g()%5) {lo+=g()%LEN[svc]; hi=lo+1;}
    int a=g()%32,d=g()%32,mode=g()%4;
    if(mode==0 || mode==1) {
        int h[32],cnt=0;
        for(int n=0;n<32;n++) if(x[lo][n]) h[cnt++]=n;
        a=h[g()%cnt];
    }
    bool changed=false;
    for(int k=lo;k<hi;k++) {
        if(mode<=1 && x[k][a]) {x[k][a]=0;changed=true;}
        if(mode!=0 && !x[k][d]) {x[k][d]=1;changed=true;}
        if(!accumulate(x[k].begin(),x[k].end(),0)) return false;
    }
    if(!changed || (mode==1 && a==d)) return false;
    double m=0,s=0;
    for(int k=0;k<28;k++) if(x[k][d]) {m+=b.m[k];s+=b.s[k];}
    return m<=b.ram[d]+1e-8 && s<=b.ssd[d]+1e-8;
}

// When both hosts are full, a legal exchange need not admit either move
// separately. Exchange a stage or a complete chain under the same two budgets.
bool exchange_hosts(Mask &x,const Budget &b,mt19937 &g,bool whole) {
    int a=g()%32, d=g()%32;
    if(a==d) return false;
    int left[28],right[28],n=0,m=0;
    for(int i=0;i<(whole?10:28);i++) {
        int k=whole?START[i]:i;
        if(x[k][a]&&!x[k][d]) left[n++]=i;
        if(x[k][d]&&!x[k][a]) right[m++]=i;
    }
    if(!n||!m) return false;
    for(int i:{left[g()%n],right[g()%m]}) {
        int start=whole?START[i]:i, count=whole?LEN[i]:1;
        for(int k=start;k<start+count;k++) swap(x[k][a],x[k][d]);
    }
    for(int j:{a,d}) {
        double ram=0.,ssd=0.;
        for(int k=0;k<28;k++) if(x[k][j]) {ram+=b.m[k];ssd+=b.s[k];}
        if(ram>b.ram[j]+1e-8 || ssd>b.ssd[j]+1e-8) return false;
    }
    return true;
}
}

static double search_layout(unsigned char *mask,const placement::Budget *b,
        const placement::Demand *data,int count,int seed,int whole,int steps,bool exchanges,
        const double *rates=nullptr) {
    using namespace placement;
    mt19937 g(seed);
    Mask x;
    memcpy(&x,mask,sizeof(x));
    double score=cost(x,data,count,rates),best=score;
    for(int i=0;i<steps;i++) {
        Mask y=x;
        for(int j=0;j<40;j++) {
            y=x;
            if(exchanges && g()%3==0 ? exchange_hosts(y,*b,g,whole) : mutate(y,*b,g,whole)) break;
            if(j==39) return best;
        }
        double val=cost(y,data,count,rates);
        double temp=.0015*exp(-6.*i/steps);
        if(val<score || generate_canonical<double,32>(g)<exp((score-val)/temp)) {
            x=y;score=val;
            if(val<best) {best=val;memcpy(mask,&x,sizeof(x));}
        }
    }
    return best;
}

extern "C" FAST_API double improve(unsigned char *mask,const placement::Budget *b,
        const placement::Demand *data,int count,int seed,int whole,int steps) {
    return search_layout(mask,b,data,count,seed,whole,steps,false);
}
extern "C" FAST_API double joint_search(unsigned char *mask,const placement::Budget *b,
        const placement::Demand *data,int count,int seed,int whole,int steps) {
    return search_layout(mask,b,data,count,seed,whole,steps,true);
}

extern "C" FAST_API double capacity_search(unsigned char *mask,const placement::Budget *b,
        const placement::Demand *data,int count,int seed,int whole,int steps,const double *rates) {
    return search_layout(mask,b,data,count,seed,whole,steps,true,rates);
}

extern "C" FAST_API double service_bounds(const unsigned char *mask,const double *rates,double *out) {
    placement::Mask x;
    memcpy(&x,mask,sizeof(x));
    return placement::capacity_shortfall(x,rates,out);
}
