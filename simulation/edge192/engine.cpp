// REBUILD192. One instance = one independent, open, causal world.
// Units: seconds, Mbit, million reference instructions. No timeout/drop path.
#include "processor.hpp"
#include "activation.hpp"
#include <memory>
#include <optional>
#include <functional>
#include <queue>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace e192 {
using std::vector;
using u64 = uint64_t;
constexpr int A=32, B=8, M=22, K=A*B, H=32768, MET=24, F=900;
constexpr int first[]={0,2,5,8,11,14,17,20,22};
constexpr double inf=std::numeric_limits<double>::infinity();
inline u64 mix(u64 x){
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline double uniform(u64 x){return ((mix(x)>>12)+0.5)*0x1p-52;}
inline void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct Sum {
    double value=0,c=0;
    void add(double d) {double y=d-c, s=value+y; c=(s-value)-y;value=s;}
};
// One prediction per active resource. Replacing a finish time never leaks stale events.
struct Calendar {
    vector<double> t;
    vector<int> ids,pos;
    explicit Calendar(int r):t(r,inf),pos(r,-1){ids.reserve(r);}
    bool less(int a,int b) const {return t[a]<t[b] || (t[a]==t[b] && a<b);}
    void put(int i,int id){ids[i]=id;pos[id]=i;}
    int top() const {return ids.empty()?-1:ids[0];}
    double next() const {return ids.empty()?inf:t[ids[0]];}
    void set(int id,double time) {
        int i=pos[id];
        t[id]=time;
        if(time==inf){
            if(i<0)return;
            pos[id]=-1;
            id=ids.back();ids.pop_back();
            if(i==int(ids.size()))return;
        }else if(i<0){i=int(ids.size());ids.push_back(id);}
        while(i && less(id,ids[(i-1)/2])){put(i,ids[(i-1)/2]);i=(i-1)/2;}
        for(;;){
            int k=2*i+1;
            if(k>=int(ids.size()))break;
            if(k+1<int(ids.size()) && less(ids[k+1],ids[k]))++k;
            if(!less(ids[k],id))break;
            put(i,ids[k]); i=k;
        }
        put(i,id);
    }
};
struct Job {
    u64 key;
    double birth,entered,scale;
    int a,b,i,at,to;
};
struct World {
    int n,r,radio,frame=0,active=0;
    u64 source,policy,arrived=0,finished=0,identity=0;
    double now=0,last=0;
    bool terminal=false;
    Sum delay,area,stay;
    vector<int> route,dest,entry,ram,ssd,refs;
    vector<double> cost,mb;
    vector<Processor> q;
    std::optional<Activation> images;
    using Wake=std::pair<double,int>;
    std::priority_queue<Wake,vector<Wake>,std::greater<Wake>> cold;
    vector<double> stamped,exposure;
    double wait=0;
    vector<Job> jobs;
    vector<int> free;
    std::array<vector<int>,M> places;
    Calendar cal;
    double *m=nullptr,*resources=nullptr,*pairs=nullptr;
    u64 *hist=nullptr;
    const double *weights=nullptr;
    World(int nodes,int edges,u64 stream,u64 decisions,const int* next,
          const int* target,const int* aps,const int* mem,const int* disk,
          const double* effort,const double* traffic):
          n(nodes),r(nodes+edges+A),radio(nodes+edges),source(stream),policy(decisions),
          route(next,next+n*n),dest(target,target+edges),entry(aps,aps+A),
          ram(mem,mem+M+n),ssd(disk,disk+M+n),refs(n*M),
          cost(effort,effort+n*M),mb(traffic,traffic+M+B),q(r),stamped(r),exposure(r),cal(r){
        check(n>0 && edges>=0,"layout");
        for(int i:entry)check(i>=0 && i<n,"AP");
        for(int i:dest)check(i>=0 && i<n,"link destination");
        for(int i=0;i<n;++i)for(int j=0;j<n;++j){
            int a=i;
            for(int h=0;a!=j;++h){
                check(h<n,"routing loop");int e=route[a*n+j];
                check(e>=0 && e<edges,"route index");a=dest[e];
            }
        }
        for(double x:cost)check(x>0 && std::isfinite(x),"CPU work");
        for(double x:mb)check(x>0 && std::isfinite(x),"network work");
    }
    void install(const uint8_t* x){
        for(int i=0;i<M;++i){
            places[i].clear();
            for(int j=0;j<n;++j){
                check(x[i*n+j]<2,"nonbinary");
                if(x[i*n+j])places[i].push_back(j);
            }
            check(!places[i].empty(),"uncovered stage");
        }
        for(int j=0;j<n;++j){
            std::int64_t a=ram[M+j],d=ssd[M+j];
            for(int i=0;i<M;++i)if(x[i*n+j]||refs[i*n+j]){
                a-=ram[i];d-=ssd[i];
            }
            check(a>=0 && d>=0,"deployment plus draining images exceeds capacity");
        }
        if(images) images->install(now,x,refs.data());
    }
    void occupancy(double t){
        check(t>=last,"inventory time");const double d=(t-last)*active;
        area.add(d);m[3]+=d;last=t;
    }
    void integrate(int z,double time){
        exposure[z]+=(time-stamped[z])*q[z].size();stamped[z]=time;
    }
    void start(int k,int z,double work){
        Job& j=jobs[k];j.entered=now;
        integrate(z,now);
        q[z].push(now,k,j.b,work);cal.set(z,q[z].next());
        resources[z*8]++;resources[z*8+1]+=work;
    }
    void send(int k){
        auto& j=jobs[k];
        if(j.at!=j.to){
            int e=route[j.at*n+j.to];
            start(k,n+e,j.scale*(j.i==first[j.b+1]?mb[M+j.b]:mb[j.i]));
        }else if(j.i==first[j.b+1]) start(k,radio+j.a,j.scale*mb[M+j.b]);
        else if(images && images->ready[j.i*n+j.to]>now){
            // The target accepts this invocation. All invocations share one
            // outstanding immutable layer pull. The CPU begins after readiness.
            j.entered=now;cold.emplace(images->ready[j.i*n+j.to],k);
        }else start(k,j.to,j.scale*cost[j.i*n+j.to]);
    }
    void dispatch(int k){
        Job& j=jobs[k];
        const auto& p=places[j.i];
        const u64 event=policy^mix(j.key*M+j.i);
        const double u=uniform(event);
        m[6]++;m[7]+=(p.size()>1);
        int choice=int(u*p.size());
        if(weights && p.size()>1){
            // Optional measured native per-event policy, 6 -> 8 -> 1 per candidate.
            // Uniform dispatch is used in all independent D experiments.
            double best=-inf;
            int c=0;
            for(int node:p){
                int link=route[j.at*n+node];
                double x[6]={j.scale,cost[j.i*n+node]/500.,q[node].rate()/3000.,
                     double(q[node].size()),double(node==j.at),node==j.at?0.:double(q[n+link].size())};
                double s=0;
                for(int h=0;h<8;++h){
                    const double* w=weights+h*8;
                    double v=w[6];for(int f=0;f<6;++f)v+=w[f]*x[f];
                    s+=w[7]*std::tanh(v);
                }
                double g=s-std::log(-std::log(uniform(policy^mix((j.key*M+j.i)*u64(n)+node))));
                if(g>best){best=g;choice=c;}++c;
            }
        }
        j.to=p[choice];
        refs[j.i*n+j.to]++;
        pairs[(j.i*n+j.to)*4]++;
        send(k);
    }
    double due() const {
        return cold.empty()?cal.next():std::min(cold.top().first,cal.next());
    }
    void complete(){
        if(!cold.empty() && cold.top().first<=cal.next()){
            const auto [t,k]=cold.top();cold.pop();
            check(t>=now && std::isfinite(t),"unavailable cold image");
            now=t;wait+=t-jobs[k].entered;stay.add(t-jobs[k].entered);send(k);return;
        }
        int z=cal.top();double t=cal.next();
        check(z>=0 && t>=now,"calendar order");now=t;
        integrate(z,t);
        auto out=q[z].pop();
        check(out.time==now,"resource clock differs from calendar");
        cal.set(z,q[z].next());
        int k=int(out.id); Job& j=jobs[k];
        double d=now-j.entered;
        stay.add(d);
        double* a=resources+z*8;
        a[2]+=d;a[3]+=out.contested;a[4]+=out.cross;
        a[5]++;a[6]+=(out.contested>0);a[7]+=(out.cross>0);
        int type=(z<n?0:z<radio?1:2);
        m[8+type]+=d;m[11+type]+=out.contested;m[14+type]+=out.cross;
        if(z<n){
            int h=j.i*n+z;
            check(refs[h]>0,"lost stage pin");
            --refs[h];
            auto b=pairs+4*h;b[1]+=d;b[2]+=out.contested;b[3]+=out.cross;
            ++j.i;
            if(j.i==first[j.b+1]){j.to=entry[j.a];send(k);}
            else dispatch(k);
        }else if(z<radio){
            j.at=dest[z-n];send(k);
        }else if(j.i==first[j.b+1]){
            occupancy(now);--active;++finished;++m[1];
            double duration=now-j.birth;
            m[2]+=duration;delay.add(duration);
            int bin=std::clamp(int(std::floor((std::log2(std::max(duration,1e-12))+24)*512)),0,H-1);
            ++hist[bin];m[17]=std::max(m[17],duration);free.push_back(k);
        }else dispatch(k);
    }
    void admit(int mark){
        int k;
        if(free.empty()){k=int(jobs.size());jobs.emplace_back();}
        else{k=free.back();free.pop_back();}
        int a=mark/B,b=mark%B;u64 key=arrived++;
        identity=mix(identity^mix(key+mark)^mix(u64(now*1e6)));
        // Bounded variation in input size shared across this request's stages.
        double scale=.5+uniform(source^mix(key+877));
        jobs[k]=Job{key,now,now,scale,a,b,first[b],entry[a],-1};
        occupancy(now);++active;m[0]++;m[5]=std::max(m[5],double(active));
        start(k,radio+a,scale*mb[first[b]]);
    }
    void run(const uint8_t* x,const double* arrivals,const double* capacity,int windows,int end,
             double* metrics,double* counters,double* assignment,u64* bins,int* history,
             uint8_t* pinned,double* load,u64* digest,const double* net){
        check(!terminal && windows>0,"finished stream");
        install(x);resources=counters;pairs=assignment;hist=bins;weights=net;
        wait=0;
        std::fill(exposure.begin(),exposure.end(),0.);
        for(int f=0;f<windows;++f,++frame){
            m=metrics+f*MET;m[5]=active;
            const double a=frame*double(F),b=a+F;
            for(int z=0;z<r;++z){
                double c=capacity[f*r+z];check(c>0 && std::isfinite(c),"resource rate");
                q[z].set(a,c);cal.set(z,q[z].next());
            }
            const double* cdf=arrivals+K*f;
            for(int i=0;i<K;++i)check(cdf[i]>=(i?cdf[i-1]:0.),"nonmonotone CDF");
            double total=cdf[K-1];check(total>=0 && std::isfinite(total),"arrival rate");
            u64 s=source^mix(frame+31);
            double t=a;
            while(total>0){
                t-=std::log(uniform(s+=0x9e3779b97f4a7c15ULL))/total;
                if(t>=b)break;
                int index=int(std::upper_bound(cdf,cdf+K,total*uniform(s+=0x9e3779b97f4a7c15ULL))-cdf);
                check(index<K,"CDF");++history[f*K+index];
                while(due()<=t)complete();
                now=t;admit(index);
            }
            while(due()<b)complete();
            now=b;occupancy(b);m[4]=active;
            m[18]=b;
            m[19]=now;m[20]=delay.value;m[21]=area.value;m[22]=stay.value;m[23]=active;
        }
        if(end){
            while(due()<inf)complete();
            check(!active && arrived==finished && std::abs(delay.value-area.value)<1e-8*(1+delay.value)
               && std::abs(stay.value-delay.value)<1e-8*(1+delay.value),"natural settlement ledger");
            terminal=true;
        }
        check(cold.empty(),"image setup overran a frame");
        m[19]=now;m[20]=delay.value;m[21]=area.value;m[22]=stay.value;m[23]=active;
        for(int i=0;i<n*M;++i)pinned[i]=refs[i]>0;
        for(int z=0;z<r;++z){
            integrate(z,now);
            q[z].advance(now);load[2*z]=q[z].size();load[2*z+1]=q[z].remaining();
        }
        *digest=identity;
    }
};
thread_local std::string error;
}
using namespace e192;
EXPORT const char* e192_error(){return error.c_str();}
EXPORT void* e192_new(int n,int links,u64 source,u64 policy,const int* next,const int* dst,
    const int* aps,const int* ram,const int* disk,const double* work,const double* traffic){
    try{return new World(n,links,source,policy,next,dst,aps,ram,disk,work,traffic);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
EXPORT void e192_delete(World* x){delete x;}
EXPORT void* e192_copy(const World* w){
    try{
        check(w && !w->terminal,"closed world");
        // All physical state has value semantics. Disconnect temporary buffers
        // owned by the previous e192_run call, including the policy pointer.
        auto p=std::make_unique<World>(*w);
        p->m=p->resources=p->pairs=nullptr;
        p->hist=nullptr;p->weights=nullptr;
        return p.release();
    }catch(const std::exception& e){error=e.what();return nullptr;}
}
EXPORT int e192_config(World* w,const double* blobs,const double* rates){
    try{
        check(!w->frame && !w->images,"management configuration");
        w->images.emplace(M,w->n,w->ssd.data(),blobs,rates);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
EXPORT void e192_ledger(World* w,double* exposure,uint8_t* cached,double* meta){
    std::copy(w->exposure.begin(),w->exposure.end(),exposure);
    exposure[w->r]=w->wait;
    if(w->images){
        std::copy(w->images->cached.begin(),w->images->cached.end(),cached);
        meta[0]=w->images->pulls;meta[1]=w->images->mbit;
    }
}
EXPORT int e192_run(World* w,const uint8_t* x,const double* arrivals,const double* capacity,
    int frames,int end,double* metrics,double* counts,double* pairs,u64* hist,int* history,
    uint8_t* pinned,double* load,u64* digest,const double* net){
    try{w->run(x,arrivals,capacity,frames,end,metrics,counts,pairs,hist,history,pinned,load,digest,net);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
