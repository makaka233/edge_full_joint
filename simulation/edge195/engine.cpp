// Fluid event engine for the REBUILD195 abstract model. Seconds, MB, Mbit, GiB.
#include "rates.hpp"
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <queue>
#include <random>
#include <string>

namespace r195 {
constexpr int stages=22, types=8;
constexpr double inf=std::numeric_limits<double>::infinity();
using Vec=std::vector<double>;
using Mask=std::vector<unsigned char>;
using Route=std::vector<int>;
using Scheduler=int (*)(int,int,int,int,double,const double*);
void require(bool p, const char* reason) { if (!p) throw std::runtime_error(reason); }

struct Job {
    double birth,size;
    int b,i,src,at;
    bool result=false;
};
struct Timed {
    double due;
    uint64_t seq;
    Job job;
    bool operator<(const Timed& o) const {
        return due!=o.due ? due>o.due : seq>o.seq;
    }
};
struct Pool {
    std::vector<Job> jobs;
    Vec work,rate,limits;
    std::vector<Route> routes;
    double last=0, due=inf;
    size_t next=0;
    double advance(double t) {
        double dt=t-last, served=0;
        for (size_t i=0;i<jobs.size();++i) {
            double v=std::min(work[i],rate[i]*dt);
            work[i]=std::max(1e-16,work[i]-v);
            served+=v;
        }
        last=t;
        return served;
    }
    void schedule() {
        due=inf;
        for (size_t i=0;i<jobs.size();++i) {
            require(rate[i]>0 && std::isfinite(rate[i]),"nonpositive continuous rate");
            double t=last+work[i]/rate[i];
            if(t<due){due=t;next=i;}
        }
    }
    Job pop() {
        Job q=jobs[next];
        jobs.erase(jobs.begin()+next);
        work.erase(work.begin()+next);
        if(!limits.empty()) limits.erase(limits.begin()+next);
        if(!routes.empty()) routes.erase(routes.begin()+next);
        return q;
    }
};

struct Env {
    int n,sites,places;
    Vec mem,disk,cap,ram,ssd,par,input,output,w,lambda,links,score;
    double up,down,rtt,read;
    Route start;
    std::vector<Route> path;
    std::mt19937_64 external,traffic;
    bool historical=false, lookahead=false;
    uint32_t ext32, traffic32, signature32=0, schedule32=0;
    Vec inverse,suffix,nextCost;
    std::array<double,types> variation{},rate{};
    std::array<int,types> hot{};
    double global=0,now=0,frame=0,arrival=inf,total=0;
    std::priority_queue<Timed> timer;
    uint64_t seq=0,signature=0;
    std::array<std::deque<Job>,stages> deferred;
    std::vector<Pool> hosts;
    std::vector<std::deque<Job>> waiting;
    Pool net;
    std::vector<int> flowCount,pins;
    Vec working,boot,loading;
    Mask live,target;
    std::deque<Mask> commands;
    bool changing=false;
    Scheduler choose;
    // See METRICS in world195.py. Per-node and per-link arrays follow the scalar ledger.
    std::array<double,40> m{};
    std::array<double,types> byType{},cost{};
    Vec demand,offered,transferred,dispatch;
    std::vector<uint64_t> histogram;
    Env(int count,uint64_t seed,const double* data,int len,Scheduler fn)
        : n(count),sites(n/4),places(n+sites),external(seed),traffic(seed^0xe7037ed1a0b428dbULL),
          hosts(n),waiting(n),pins(n*stages),working(n),boot(n,inf),loading(n),live(n*stages),
          choose(fn),demand(sites*types),offered(n),dispatch(n*stages),histogram(4096) {
        auto take=[&](int k){
            require(k>=0 && k<=len,"truncated input");
            Vec a(data,data+k);data+=k;len-=k;return a;
        };
        ram=take(n);ssd=take(n);cap=take(n);mem=take(stages);disk=take(stages);
        par=take(stages);input=take(stages);output=take(stages);w=take(stages*n);
        lambda=take(types);
        for(double x:take(types+1)) start.push_back(int(x));
        auto cfg=take(7);up=cfg[0];down=cfg[1];rtt=cfg[2];read=cfg[3];
        historical=cfg[5]!=0;lookahead=cfg[6]!=0;
        ext32=uint32_t(seed);traffic32=ext32+723151u;
        links=take(int(cfg[4]));flowCount.resize(links.size());transferred.resize(links.size());
        score.resize(n);
        for(int a=0;a<places*places;a++) {
            int k=int(take(1)[0]);Route p;
            for(double e:take(k)) {
                require(e>=0 && e<links.size(),"invalid route");p.push_back(int(e));
            }
            require(!p.empty() || a/places==a%places,"disconnected");
            path.push_back(std::move(p));
        }
        require(len==0,"unused system parameters");
        if(lookahead){
            suffix.resize(n);nextCost.resize(n);
            for(const auto& p:path){
                double c=inf;
                for(int h:p)c=std::min(c,links[h]);
                inverse.push_back(1/c);
            }
        }
        for(auto& h:hot)h=int(uniform(external)*sites);
    }
    double uniform(std::mt19937_64& gen){
        if(historical){
            uint32_t& z=(&gen==&external ? ext32 : traffic32);
            z=z*1664525u+1013904223u;
            return (z+.5)/4294967296.;
        }
        return ((gen()>>12)+.5)*0x1p-52;
    }
    void nextArrival(){
        arrival=now-std::log(uniform(traffic))/total;
        if(arrival>=frame)arrival=inf;
    }
    void nextFrame(){
        global=.7*global+.3*(2*uniform(external)-1);
        total=0;
        for(int b=0;b<types;b++){
            variation[b]=.65*variation[b]+.35*(2*uniform(external)-1);
            if(uniform(external)<.25)hot[b]=int(uniform(external)*sites);
            rate[b]=lambda[b]*(1+.22*global)*(1+.5*variation[b]);total+=rate[b];
        }
        frame+=900; nextArrival();
    }
    void spawn(){
        int b=0; double a=uniform(traffic)*total;
        while(b<types-1 && a>=rate[b])a-=rate[b++];
        double size=historical ? .75+.5*uniform(traffic):0;
        int s=uniform(traffic)<.4 ? hot[b] : int(uniform(traffic)*sites);
        Job q{now,historical?size:.75+.5*uniform(traffic),b,start[b],s+n,s+n};
        double d=rtt/2+8*input[q.i]*q.size/up;
        timer.push({now+d,seq++,q});
        m[0]++;m[5]+=d;m[6]=std::max(m[6],m[0]-m[1]);
        demand[s*types+b]++;byType[b]++;
        signature=signature*0x9e3779b97f4a7c15ULL+uint64_t((now+d)*1e7);
        signature=signature*31+uint64_t(q.size*1e8)+s*types+b;
        signature32=signature32*31u+uint32_t(uint64_t((now+d)*1e5+.5))+b*sites+q.src+uint32_t(1e4*q.size);
        nextArrival();
    }
    void bill(double t) {
        require(t>=now,"clock reversal");
        double dt=t-now;
        m[2]+=dt*(m[0]-m[1]);m[4]+=dt*net.jobs.size();
        m[7]+=dt*m[8];m[9]+=dt*m[10];now=t;
    }
    double buffer(Job q) const {
        return .125+(input[q.i]+output[q.i])*q.size/1073.741824;
    }
    void solveHost(int j){
        Pool& p=hosts[j];
        while(!waiting[j].empty()){
            auto q=waiting[j].front();
            if(working[j]+buffer(q)>ram[j]/14)break;
            working[j]+=buffer(q);
            waiting[j].pop_front();
            p.jobs.push_back(q);p.limits.push_back(par[q.i]);
            p.work.push_back(w[q.i*n+j]*q.size);
        }
        cpu(cap[j],p.work,p.limits,p.rate);
        p.schedule();
    }
    void arrive(Job q){
        if(q.result){
            double t=now-q.birth;
            m[1]++;m[11]+=t;m[12]=std::max(m[12],t);cost[q.b]+=t;
            const auto bin=size_t(1000*t);
            if(bin>=histogram.size())histogram.resize(std::max(bin+1,2*histogram.size()));
            histogram[bin]++;
            if(t>=1000)m[37]++;
            if(t>1)m[13]++;
            return;
        }
        int j=q.at;
        m[14]+=hosts[j].advance(now);
        waiting[j].push_back(q);m[8]++;
        solveHost(j);
    }
    void solveNet(){
        m[15]=std::max(m[15],allocate(links,net.routes,net.work,net.rate));
        net.schedule();
    }
    // R1 diagnostic S. Uses only current occupancy and the remaining chain.
    // Static path costs for future transfers include the response to ingress.
    void continuation(const Job& q){
        bool any=false;
        int last=start[q.b+1]-1;
        for(int i=last;i>=q.i;--i){
            bool here=false;
            for(int j=0;j<n;++j){
                if(!live[i*n+j]){nextCost[j]=inf;continue;}
                here=true;
                double after=0, bits=8*output[i]*q.size;
                if(i==last){
                    int p=j*places+q.src;
                    after=bits*inverse[p]+.00005*path[p].size();
                }else if(any){
                    after=inf;
                    for(int k=0;k<n;++k)if(suffix[k]!=inf){
                        int p=j*places+k;
                        after=std::min(after,suffix[k]+bits*inverse[p]+.00005*path[p].size());
                    }
                }
                double load=1.+(i==q.i?1.:.3)*(hosts[j].jobs.size()+waiting[j].size());
                nextCost[j]=after+w[i*n+j]*q.size*std::max(1/par[i],load/cap[j]);
            }
            any=here;
            suffix.swap(nextCost);
        }
    }
    void route(Job q){
        int from=q.at,to=q.src;
        double mb;
        if(!q.result){
            int i=q.i;
            std::fill(score.begin(),score.end(),inf);
            double best=inf;
            if(lookahead)continuation(q);
            for(int j=0;j<n;j++)if(live[i*n+j]){
                double bottleneck=0;
                auto& p=path[from*places+j];
                for(auto h:p)bottleneck=std::max(bottleneck,(1.+flowCount[h])/links[h]);
                double load=1.+hosts[j].jobs.size()+waiting[j].size();
                double v=q.size*(w[i*n+j]*std::max(1/par[i],load/cap[j])+8*input[i]*bottleneck)+.00005*p.size();
                if(lookahead)v=suffix[j]+8*q.size*input[i]*bottleneck+.00005*p.size();
                score[j]=v;
                if(v<best){best=v;to=j;}
            }
            if(best==inf){deferred[i].push_back(q);m[10]++;return;}
            if(choose)to=choose(q.b,i,from,n,q.size,score.data());
            require(to>=0&&to<n&&live[i*n+to],"S returned unavailable node");
            pins[i*n+to]++;dispatch[i*n+to]++;m[16]++;
            schedule32=schedule32*33u+to+i*n;
            offered[to]+=w[i*n+to]*q.size;
            mb=input[i]*q.size;
            if(i!=start[q.b]){
                m[17]+=mb;
                if(to!=from)m[18]+=mb;
                if(to/4!=from/4)m[19]+=mb;
            }
        }else mb=output[q.i]*q.size;
        q.at=to;
        if(to==from){arrive(q);return;}
        m[20]+=net.advance(now);
        net.jobs.push_back(q);net.work.push_back(8*mb);m[21]+=8*mb;
        auto& p=path[from*places+to];net.routes.push_back(p);
        for(int h:p){flowCount[h]++;transferred[h]+=8*mb;}
        solveNet();
    }
    void completeFlow(){
        m[20]+=net.advance(now);
        auto& p=net.routes[net.next];
        double d=p.size()*.00005;
        for(int h:p)flowCount[h]--;
        m[4]+=d;
        Job q=net.pop();solveNet();
        if(q.result){
            double air=rtt/2+8*output[q.i]*q.size/down;
            d+=air;m[5]+=air;
        }
        timer.push({now+d,seq++,q});
    }

    // Static data is on a pre-provisioned volume. Each host drains retired
    // assignments before loading the newly resident working sets in parallel
    // with other hosts. Old/new RAM and disk allocations never overlap.
    void prepare(int j){
        if(loading[j]<0 || boot[j]!=inf)return;
        for(int k=j;k<n*stages;k+=n)if(!target[k] && pins[k])return;
        boot[j]=now+loading[j]/read;
    }
    void launch(){
        if(changing||commands.empty())return;
        target=std::move(commands.front());commands.pop_front();
        changing=true;m[22]++;
        for(int j=0;j<n;j++){
            loading[j]=0;
            for(int k=j;k<n*stages;k+=n){
                if(target[k]&&!live[k]){
                    loading[j]+=mem[k/n];m[23]++;m[24]+=mem[k/n];
                }
                if(!target[k])live[k]=0;
            }
            prepare(j);
        }
    }
    void activate(int j){
        loading[j]=-1;boot[j]=inf;
        for(int k=j;k<n*stages;k+=n)live[k]=target[k];
        // Resolve every host finishing at this instant before S sees the set.
        if(*std::min_element(boot.begin(),boot.end())==now)return;
        if(m[10]>0)for(int i=0;i<stages;i++){
            auto z=deferred[i].size();
            while(z--){
                auto q=deferred[i].front();deferred[i].pop_front();m[10]--;
                route(q);
            }
        }
        if(std::all_of(loading.begin(),loading.end(),[](double v){return v<0;})){
            require(live==target,"deployment mismatch");
            changing=false;m[25]++;launch();
        }
    }
    void decision(const unsigned char* x){
        if(!x){require(!target.empty(),"initial action missing");return;}
        Mask proposed(x,x+n*stages);
        if(target.empty()){
            live=target=proposed;
            for(int j=0;j<n;j++){
                double v=0;
                for(int k=j;k<n*stages;k+=n)if(live[k])v+=mem[k/n];
                m[26]=std::max(m[26],v/read);
            }
            return;
        }
        if(proposed==(commands.empty()?target:commands.back()))return;
        commands.push_back(std::move(proposed));launch();
    }
    void finishCpu(int j){
        Pool& p=hosts[j];m[14]+=p.advance(now);
        Job q=p.pop();working[j]-=buffer(q);m[8]--;
        solveHost(j);
        --pins[q.i*n+j];
        if(changing)prepare(j);
        if(q.i+1==start[q.b+1])q.result=true;
        else q.i++;
        route(q);
    }
    void run(double until){
        bool drain=until==inf;
        for(;;){
            double t=drain?inf:frame;
            int who=-1;
            if(!drain&&arrival<t){t=arrival;who=-2;}
            if(net.due<t){t=net.due;who=-3;}
            if(!timer.empty()&&timer.top().due<t){t=timer.top().due;who=-4;}
            for(int j=0;j<n;j++){
                if(hosts[j].due<t){t=hosts[j].due;who=j;}
                if(boot[j]<t){t=boot[j];who=n+j;}
            }
            if(t>=until){if(!drain)bill(until);break;}
            bill(t);m[27]++;
            if(who==-1)nextFrame();
            else if(who==-2)spawn();
            else if(who==-3)completeFlow();
            else if(who==-4){
                auto q=timer.top().job;timer.pop();
                if(!q.result && q.at>=n)route(q);else arrive(q);
            }else if(who<n)finishCpu(who);
            else activate(who-n);
        }
        m[28]=now;m[29]=changing;m[30]=commands.size();m[31]=signature>>32;
        m[32]=signature&0xffffffffULL;
        m[38]=signature32;m[39]=schedule32;
        m[33]=std::accumulate(offered.begin(),offered.end(),0.);
        if(!drain)return;
        require(m[0]==m[1]&&!changing&&commands.empty()&&m[8]==0&&m[10]==0,"unfinished work");
        require(std::all_of(pins.begin(),pins.end(),[](int v){return !v;}),"pin leak");
        auto close=[](double a,double b){return std::abs(a-b)<=1e-7*std::max(1.,a);};
        require(close(m[2],m[11])&&close(m[2],m[4]+m[5]+m[7]+m[9]),"residence accounting");
        require(close(m[14],m[33])&&close(m[20],m[21]),"work accounting");
        double jobs=0;
        for(int i=0;i<types;i++)jobs+=byType[i]*(start[i+1]-start[i]);
        require(jobs==m[16],"lost stage");
        for(int k=0;k<3;k++){
            double tail=m[1]*std::array<double,3>{.95,.99,.999}[k];
            for(size_t h=0;h<histogram.size();h++){
                tail-=histogram[h];
                if(tail<=0){m[34+k]=h*.001;break;}
            }
        }
    }
    void exportTo(double* out){
        auto copy=[&](const auto& a){out=std::copy(a.begin(),a.end(),out);};
        copy(m);copy(byType);copy(cost);copy(demand);copy(offered);copy(transferred);copy(dispatch);copy(live);
    }
};
}
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static thread_local std::string error;
API const char* err195(){return error.c_str();}
API r195::Env* open195(int n,uint64_t seed,const double* spec,int len,r195::Scheduler s){
    try{return new r195::Env(n,seed,spec,len,s);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
API void close195(r195::Env* e){delete e;}
API int step195(r195::Env* e,const unsigned char* x,double seconds,double* out){
    try{
        if(seconds>0)e->decision(x);
        e->run(seconds>0?e->now+seconds:r195::inf);
        e->exportTo(out);return 0;
    }catch(const std::exception& ex){error=ex.what();return -1;}
}
