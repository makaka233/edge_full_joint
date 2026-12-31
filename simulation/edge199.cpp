// REBUILD199. Continuous-time network, units s, core s, MiB.
// No episode cost estimation or policy learning in this translation unit.
#include "wire199.hpp"
#include <queue>
#include <cstdint>
#include <cstring>
#include <string>
#include <array>
using namespace std;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace sim {
constexpr double INF=1e99;
constexpr int NSTAT=24, NBINS=4096;
#ifdef REBUILD201
constexpr int MAX_BU=16, MAX_ST=48;
#else
constexpr int BU=8, ST=22, MAX_BU=BU, MAX_ST=ST;
#endif
void require(bool ok,const char* s){if(!ok) throw runtime_error(s);}
struct RNG{
    uint64_t x;
    uint64_t next(){
        uint64_t z=(x+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    double u(){return ((next()>>12)+.5)*0x1p-52;}
};
struct Request{
    double entry,size,bytes,stamp;
    double eps[3],factor[3];
    int home,k,i,node;
};
struct Note{
    double due;
    int id,kind; // 0: upload, 1: payload propagated, 2: artifact propagated
    bool operator<(const Note& b)const{
        if(due!=b.due)return due>b.due;
        return kind==b.kind?id>b.id:kind>b.kind;
    }
};
struct Job{ int id; double left,rate,peak; };
struct Host{
    vector<Job> tasks;
    double stamp=0,finish=INF,load=0,rate=0;
    int first=-1;
    // Only advance this host when its own set of active jobs changes.
    double remaining(double t)const{return max(0.,load-rate*(t-stamp));}
};
struct Flow{int id,path;double left,rate;}; // negative id for image
struct Sim{
#ifdef REBUILD201
    // Per-instance extents, including for the demand stride and packed outputs.
    // A single DLL can serve different catalogues concurrently.
    const int BU,ST;
#endif
    int n,m,frames;
    const double *ram,*ssd,*cp,*bw,*prop,*demand,*r,*s,*p,*work,*data,*inputs;
    const int* off;
    vector<vector<int>> paths;
    vector<double> capacity,inv,tail,used,rateVec,demVec;
    vector<int> component;
    vector<unsigned char> tags,visited;
    vector<double> sq,edgeSum,outSum;
    vector<vector<int>> rows;
    vector<Host> hosts;
    vector<Flow> flows;
    vector<Request> pool;
    vector<int> freeIds,target,ref,ready,loading;
    vector<int> copies[MAX_ST],wait[MAX_ST];
    priority_queue<Note> notes;
    RNG rng;
    uint64_t digest=0;
    double stats[MAX_BU][NSTAT]={},hist[NBINS]={},summary[32]={};
    vector<double> dist,seen,offered,serviced,traffic,sent,visits;
    double time=0,arr=INF,flowTime=0,wireEnd=INF,hostEnd=INF,rate=0;
    int frame=-1,finishHost=-1,finishWire=-1,pending=0;
    long long open=0;
    bool pre=false;
#ifdef REBUILD201
    Sim(void** a,int n_,int m_,int frames_,uint64_t seed,int businesses,int stages):
      BU(businesses),ST(stages),
#else
    Sim(void** a,int n_,int m_,int frames_,uint64_t seed):
#endif
      n(n_),m(m_),frames(frames_),ram((double*)a[0]),ssd((double*)a[1]),
      cp((double*)a[2]),bw((double*)a[3]),prop((double*)a[4]),demand((double*)a[5]),
      r((double*)a[6]),s((double*)a[7]),p((double*)a[8]),work((double*)a[9]),
      data((double*)a[10]),inputs((double*)a[11]),off((int*)a[12]),
      paths((n+1)*n),capacity(m),inv(paths.size()),tail(ST*n),used(m),tags(m),edgeSum(m),outSum(4*m),
      hosts(n),target(ST*n),ref(ST*n),ready(ST*n),loading(ST*n),rng{seed},
      dist(n*BU),seen(n*BU),offered(n),serviced(n),traffic(m),sent(m),visits(ST*n) {
        auto z=(int*)a[13];
        for(int i=0;i<(int)paths.size();++i)for(int e=0;e<m;++e)
            if(z[i*m+e]) paths[i].push_back(e);
        updateCap(0);
    }
    const double* cpu()const{return cp+max(frame,0)*n;}
    void updateCap(int f){
        copy(bw+f*m,bw+(f+1)*m,capacity.begin());
        for(int k=0;k<(int)paths.size();++k){
            double a=INF;
            for(int e:paths[k])a=min(a,capacity[e]);
            inv[k]=paths[k].empty()?0:1/a;
        }
    }
    void refresh(int b){
        for(int i=off[b];i<off[b+1];++i){
            copies[i].clear();
            for(int j=0;j<n;++j)if(target[i*n+j]&&ready[i*n+j])copies[i].push_back(j);
        }
    }
    void advanceCpu(int j){
        Host& h=hosts[j];
        for(auto& x:h.tasks){
            double d=min(x.left,(time-h.stamp)*x.rate);
            x.left-=d;serviced[j]+=d;
        }
        h.stamp=time;
    }
    void solveCpu(int j){
        Host& h=hosts[j];
        auto& a=h.tasks;
        double c=cpu()[j],sum=0,full=0;
        h.load=0;h.rate=0;h.finish=INF;h.first=-1;
        for(auto& x:a){
            full+=x.peak;
            h.load+=x.left;
            x.rate=sqrt(max(x.left,1e-20));
            sum+=x.rate;
        }
        if(!a.empty()&&full>c){
            double f=c/sum;
            for(;;){
                double fixed=0,rest=0;
                for(auto& x:a)if(x.rate*f>=x.peak)fixed+=x.peak;else rest+=x.rate;
                if(rest<=0)break;
                double g=(c-fixed)/rest;
                if(g<=f*(1+1.e-13))break;
                f=g;
            }
            for(auto& x:a)x.rate=min(x.rate*f,x.peak);
        }else for(auto& x:a)x.rate=x.peak;
        for(int k=0;k<(int)a.size();++k){
            h.rate+=a[k].rate;
            double due=time+a[k].left/a[k].rate;
            if(due<h.finish){h.finish=due;h.first=k;}
        }
        require(abs(h.rate-min(c,full))<1.e-7,"invalid CPU KKT");
        if(j==finishHost){
            hostEnd=INF;finishHost=-1;
            for(int l=0;l<n;++l)if(hosts[l].finish<hostEnd){hostEnd=hosts[l].finish;finishHost=l;}
        }else if(h.finish<hostEnd){hostEnd=h.finish;finishHost=j;}
    }
    void issue(int id){
        auto& q=pool[id];
        if(q.i==off[q.k+1]){finish(id);return;}
        int j=q.node;
        require(ready[q.i*n+j],"assignment lost");
        double w=work[q.i*n+j]*q.size*q.eps[q.i-off[q.k]];
        stats[q.k][7]+=w/min(p[q.i],cpu()[j]);
        stats[q.k][8]+=w;
        offered[j]+=w;
        advanceCpu(j);
        q.stamp=time;
        hosts[j].tasks.push_back({id,w,0,p[q.i]});
        solveCpu(j);
    }
    void takeCpu(){
        int j=finishHost;
        auto& h=hosts[j];
        advanceCpu(j);
        int id=h.tasks[h.first].id;
        require(h.tasks[h.first].left<2.e-7,"cpu unfinished");
        // The queue event is at the nearest representable finish time.
        // Account for its remaining fraction explicitly, and expose the sum.
        summary[21]+=h.tasks[h.first].left;
        summary[22]=max(summary[22],h.tasks[h.first].left);
        serviced[j]+=h.tasks[h.first].left;
        h.tasks[h.first]=h.tasks.back();
        h.tasks.pop_back();
        solveCpu(j);
        auto& q=pool[id];
        stats[q.k][4]+=time-q.stamp;
        int a=q.i*n+j;
        --ref[a];
        require(ref[a]>=0,"negative reference");
        if(!ref[a]&&!target[a]){ready[a]=0;startImages(j);}
        q.bytes=data[q.i]*q.size*q.factor[q.i-off[q.k]];
        q.stamp=time;
        if(++q.i==off[q.k+1]){
            if(j==q.home)finish(id);else transfer(id,j,q.home);
        }else{
            stats[q.k][10]+=q.bytes;choose(id);
        }
    }
    void advanceWire(){
        double dt=time-flowTime;
        for(auto& f:flows){
            double d=min(f.left,f.rate*dt); f.left-=d;
            for(int e:paths[f.path])sent[e]+=d;
        }
        flowTime=time;
    }
    // The KKT solution of disjoint link sets is separable. Refresh rates only
    // in the changed component; unrelated flows retain their previous clocks.
    void solveWire(int changed=-1){
        wireEnd=INF;finishWire=-1;
        int count=(int)flows.size();
        if(!count)return;
        ++summary[8];
        component.clear();
        if(changed<0){
            for(int k=0;k<count;++k)component.push_back(k);
        }else{
            for(int e:paths[changed])tags[e]=1;
            visited.assign(count,0);
            bool again=true;
            while(again){
                again=false;
                for(int k=0;k<count;++k)if(!visited[k]){
                    auto& edges=paths[flows[k].path];
                    for(int e:edges)if(tags[e]){
                        component.push_back(k);visited[k]=1;
                        for(int a:edges)tags[a]=1;
                        again=true;break;
                    }
                }
            }
            for(int k:component)for(int e:paths[flows[k].path])tags[e]=0;
            for(int e:paths[changed])tags[e]=0;
        }
        int len=int(component.size());
        if(len==1){
            auto& f=flows[component[0]];f.rate=1/inv[f.path];
        }else if(len>1){
            // One exact step when proportional rates of saturated rows
            // already meet stationarity. Otherwise use the general dual.
            double peak=0; int choke=-1;
            sq.resize(len);
            for(int l=0;l<len;++l){
                auto& f=flows[component[l]];
                sq[l]=sqrt(max(f.left,1.e-14));
                for(int e:paths[f.path]){
                    edgeSum[e]+=sq[l];
                    double z=edgeSum[e]/capacity[e];
                    if(z>peak){peak=z;choke=e;}
                }
            }
            bool common=true;
            for(int k:component){
                auto& edges=paths[flows[k].path];
                common=common&&find(edges.begin(),edges.end(),choke)!=edges.end();
                for(int e:edges)edgeSum[e]=0;
            }
            if(common){
                for(int l=0;l<len;++l)flows[component[l]].rate=sq[l]/peak;
                ++summary[19];
            }else{
                if((int)rows.size()!=len)rows.resize(len);
                demVec.resize(len);
                for(int l=0;l<len;++l){
                    auto& f=flows[component[l]];
                    rows[l]=paths[f.path];demVec[l]=max(f.left,1.e-14);
                }
                double gap=net199::solve(rows,demVec,capacity,rateVec);
                require(isfinite(gap),"nonfinite network objective");
                summary[9]=max(gap,summary[9]);
                if(gap>1.e-7)++summary[10];
                ++summary[20];
                for(int l=0;l<len;++l)flows[component[l]].rate=rateVec[l];
            }
        }
        for(int k=0;k<count;++k){
            auto& f=flows[k];
            require(f.rate>0&&isfinite(f.rate),"invalid link rate");
            double t=time+f.left/f.rate;
            if(t<wireEnd){wireEnd=t;finishWire=k;}
        }
        for(int k:component)for(int e:paths[flows[k].path])used[e]+=flows[k].rate;
        for(int k:component)for(int e:paths[flows[k].path]){
            require(used[e]<=capacity[e]*(1+1e-8),"link capacity exceeded");
            used[e]=0;
        }
    }
    void startFlow(int id,int path,double size){
        for(int e:paths[path])traffic[e]+=size;
        flows.push_back({id,path,size,0});
    }
    void transfer(int id,int j,int k){
        auto& q=pool[id];
        int path=j*n+k;
        auto t=stats[q.k];
        t[9]+=q.bytes;t[11]+=q.bytes*inv[path]+prop[path];
        if(q.i>off[q.k]&&q.i<off[q.k+1]){t[12]+=q.bytes;++t[13];}
        q.node=k;q.stamp=time;
        advanceWire();
        startFlow(id,path,q.bytes);
        solveWire(path);
    }
    void takeWire(){
        advanceWire();
        auto f=flows[finishWire];
        require(f.left<2.e-5,"incomplete flow");
        summary[23]+=f.left;summary[24]=max(summary[24],f.left);
        for(int e:paths[f.path])sent[e]+=f.left;
        flows[finishWire]=flows.back();flows.pop_back();
        solveWire(f.path);
        notes.push({time+prop[f.path],f.id<0?-1-f.id:f.id,f.id<0?2:1});
    }

    // The same online dispatcher sees active work on the full route at
    // every stage. No reservations. Only the next action is executed.
    double transit(int from,int to,double bytes,int layer)const{
        if(from==to)return 0.;
        const int path=from*n+to;
        double t=bytes*inv[path];
        const double* busy=outSum.data()+layer*m;
        for(int e:paths[path])if(busy[e]>0.)
            t=max(t,(bytes+busy[e])/capacity[e]);
        return t+prop[path];
    }
    void choose(int id){
        auto& q=pool[id];
        const int i=q.i;
        if(copies[i].empty()){wait[i].push_back(id);return;}
        stats[q.k][6]+=time-q.stamp;
        int dest=-1;
        double best=INF;
        const double x=q.size;
        const int last=off[q.k+1]-1;
        // Layer 0 knows the incoming size, later ones use conditional means.
        double volume[4]={q.bytes};
        for(int z=i;z<=last;++z)volume[1+z-i]=data[z]*x;
        for(auto& f:flows){
            double left=max(0.,f.left-f.rate*(time-flowTime));
            for(int z=0;z<=last-i+1;++z){
                double charge=min(left,sqrt(volume[z]*left));
                for(int e:paths[f.path])outSum[m*z+e]+=charge;
            }
        }
        // Backward shortest remaining time over all currently ready copies.
        // Recompute after each step. An empty downstream layer leaves its
        // unknown suffix unpriced until an actual stage becomes available.
        for(int r=last;r>=i;--r){
            const int z=r-i;
            for(int j:copies[r]){
                double w=work[r*n+j]*x;
#ifdef REBUILD200
                // Estimate the work competing with this job. A predecessor
                // cannot consume more than its remaining work, its own cap
                // over our horizon, or its relative sqrt-weight entitlement.
                const auto& h=hosts[j];
                double c=cpu()[j], base=w/min(p[r],c);
                if(!h.tasks.empty()){
                    double remaining=0,peaks=0;
                    double lead=0.;
                    for(int k=i;k<r;++k)lead+=minWork[k]*x;
                    for(auto& a:h.tasks){
                        double l=max(0.,a.left-(time-h.stamp+lead)*a.rate);
                        remaining+=min(l,sqrt(w*l));
                        if(l>0.)peaks+=a.peak;
                    }
                    if(peaks+p[r]>c){
                        double upper=(w+remaining)/c;
                        if(upper>base){
                            double claim=0.;
                            for(auto& a:h.tasks){
                                double l=max(0.,a.left-(time-h.stamp+lead)*a.rate);
                                claim+=min(min(l,sqrt(w*l)),upper*a.peak);
                            }
                            base=max(base,(w+claim)/c);
                        }
                    }
                }
#else
                double base=max(w/p[r],(w+hosts[j].remaining(time))/cpu()[j]);
#endif
                double rest=0.;
                if(r==last)rest=transit(j,q.home,volume[z+1],z+1);
                else if(!copies[r+1].empty()){
                    rest=INF;
                    for(int k:copies[r+1]){
                        double sub=tail[(r+1)*n+k];
                        if(sub<rest)rest=min(rest,sub+transit(j,k,volume[z+1],z+1));
                    }
                }
                tail[r*n+j]=base+rest;
                if(r==i){
                    double eta=base+rest+transit(q.node,j,q.bytes,0);
                    if(eta<best){best=eta;dest=j;}
                }
            }
        }
        for(auto& f:flows)for(int e:paths[f.path])
            for(int z=0;z<=last-i+1;++z)outSum[m*z+e]=0.;
        require(dest>=0,"S no valid decision");
        ++stats[q.k][14]; ++visits[i*n+dest]; ++ref[i*n+dest];
        if(dest==q.node)issue(id);else transfer(id,q.node,dest);
    }
    void finish(int id){
        auto& q=pool[id];
        auto row=stats[q.k];
        double dur=time-q.entry;
        summary[18]=time;
        ++row[1];row[2]+=dur;row[15]=max(row[15],dur);
        if(dur>=1)++row[16];
        if(dur>=10)++row[17];
        if(dur>=128)++row[18];
        // 1/128 octave bins. Percentiles are reported as intervals.
        uint64_t bits;
        memcpy(&bits,&dur,8);
        int bin=int(bits>>45)-(1023-12)*128;
        ++hist[clamp(bin,0,NBINS-1)];
        --open;freeIds.push_back(id);
    }
    void takeNote(){
        auto e=notes.top();notes.pop();
        if(e.kind==2){
            int a=e.id, i=a/n, b=0;
            while(off[b+1]<=i)++b;
            loading[a]=0;ready[a]=1;--pending;
            require(target[a],"untargeted download");
            if(pre)return;
            refresh(b);
            for(int id:wait[i])choose(id);
            wait[i].clear();
        }else if(e.kind==0)choose(e.id);
        else{
            auto& q=pool[e.id];
            auto st=stats[q.k];
            st[5]+=time-q.stamp;
            st[q.i==off[q.k]?19:(q.i==off[q.k+1]?21:20)]+=time-q.stamp;
            issue(e.id);
        }
    }
    void startImages(int j){
        double mr=ram[j],ms=ssd[j];
        for(int i=0;i<ST;++i)if(ready[i*n+j]||loading[i*n+j]){mr-=r[i];ms-=s[i];}
        require(mr>=-1.e-8&&ms>=-1.e-8,"reservation error");
        bool any=false;
        for(int i=0;i<ST;++i){
            int a=i*n+j;
            if(!target[a]||ready[a]||loading[a]||mr+1e-9<r[i]||ms+1e-9<s[i])continue;
            if(!any)advanceWire();
            any=true;
            mr-=r[i];ms-=s[i];loading[a]=1;
            startFlow(-1-a,n*n+j,1024*s[i]);
            ++summary[11];summary[12]+=s[i];
        }
        if(any&&!pre)solveWire(n*n+j);
    }
    void install(const int* x,bool warm){
        if(equal(target.begin(),target.end(),x))return;
        require(!pending,"T called before previous activation finished");
        for(int i=0;i<ST;++i){
            int cover=0;
            for(int j=0;j<n;++j){
                int k=i*n+j;require(x[k]==0||x[k]==1,"nonbinary X");cover+=x[k];
            }
            require(cover>0,"uncovered stage");
        }
        for(int j=0;j<n;++j){
            double mr=0,ms=0;
            for(int i=0;i<ST;++i)if(x[i*n+j]){mr+=r[i];ms+=s[i];}
            require(mr<=ram[j]+1.e-9&&ms<=ssd[j]+1.e-9,"illegal target");
        }
        pre=warm;
        ++summary[13];
        for(int a=0;a<ST*n;++a){
            target[a]=x[a];
            if(!x[a]&&!ref[a])ready[a]=0;
            if(x[a]&&!ready[a])++pending;
        }
        for(int j=0;j<n;++j)startImages(j);
        if(pre){
            solveWire();
            while(pending){
                if(notes.empty()||wireEnd<notes.top().due){
                    require(wireEnd<INF,"stuck initial download");time=wireEnd;takeWire();
                }else{time=notes.top().due;takeNote();}
            }
            summary[14]=time;
            pre=false;time=flowTime=0;
        }
        for(int b=0;b<BU;++b)refresh(b);
    }
    void nextArrival(){
        arr=rate>0?time-log(rng.u())/rate:INF;
    }
    void takeArrival(){
        int slot=int(upper_bound(dist.begin(),dist.end(),rng.u()*rate)-dist.begin());
        int b=slot%BU,h=slot/BU;
        ++seen[slot];++open;
        summary[2]=max(summary[2],double(open));
        int id;
        if(freeIds.empty()){id=(int)pool.size();pool.emplace_back();}
        else{id=freeIds.back();freeIds.pop_back();}
        Request& q=pool[id];
        q.home=h;q.k=b;q.node=h;q.i=off[b];q.entry=time;
        double u=rng.u();
        q.size=u<.5?.5+sqrt(.5*u):1.5-sqrt(.5*(1-u));
        for(int k=0;k<3;++k){q.eps[k]=.85+.3*rng.u();q.factor[k]=.8+.4*rng.u();}
        q.bytes=q.size*inputs[b];
        double ul=.004+.008*rng.u()+q.bytes*(8.*1048576.e-6)/(40+80*rng.u());
        q.stamp=time+ul;
        notes.push({q.stamp,id,0});
        auto st=stats[b];
        ++st[0];st[3]+=ul;st[22]+=q.bytes;
        double lower=ul;
        for(int i=off[b];i<off[b+1];++i)lower+=minWork[i]*q.size*q.eps[i-off[b]];
        st[23]+=lower;
        uint64_t bits;
        memcpy(&bits,&q.stamp,8);
        digest=(digest^bits^uint64_t(slot)^rng.x)*0x100000001b3ULL;
        nextArrival();
    }
    double minWork[MAX_ST];
    void tick(){
        ++frame;
        for(int j=0;j<n;++j)advanceCpu(j);
        advanceWire();
        updateCap(frame);
        for(int j=0;j<n;++j)solveCpu(j);
        solveWire();
        for(int b=0;b<BU;++b)refresh(b);
        if(frame%3==0){
            rate=0;
            for(int i=0;i<BU*n;++i){rate+=demand[(frame/3)*BU*n+i];dist[i]=rate;}
            nextArrival();
        }
        if(frame==0)for(int i=0;i<ST;++i)
            minWork[i]=*min_element(work+i*n,work+(i+1)*n)/p[i];
    }
    void run(double end,bool drain){
        require(end>=time&&end<=frames*300.,"invalid interval");
        while(true){
            double nextTime=min(min(arr,hostEnd),wireEnd);
            if(!notes.empty())nextTime=min(nextTime,notes.top().due);
            double change=(frame+1)*300.;
            if(!drain&&min(change,nextTime)>=end){
                summary[0]+=open*(end-time);time=end;
                if(end>0&&fmod(end,900.)==0.)summary[3]=max(summary[3],double(open));
                break;
            }
            if(drain&&nextTime==INF){
                require(open==0&&!pending,"unfinished request or installation");break;
            }
            if(!drain)nextTime=min(change,nextTime);
            require(nextTime>=time&&nextTime<INF,"time order");
            summary[0]+=open*(nextTime-time);
            time=nextTime;
            if(!drain&&time==change){
                if(frame>=0&&(frame+1)%3==0)summary[3]=max(summary[3],double(open));
                tick();
            }else if(time==arr)takeArrival();
            else if(time==hostEnd)takeCpu();
            else if(time==wireEnd)takeWire();
            else takeNote();
        }
    }
    void step(const int* x,double end,int flags,void** out){
        if(x)install(x,flags&1);
        run(end,false);
        if(flags&2){arr=INF;run(end,true);}
        summary[1]=double(open);
        summary[4]=time;
        summary[5]=pending;
        summary[6]=double(digest>>32);
        summary[7]=double(digest&0xffffffff);
        summary[15]=double(count(target.begin(),target.end(),1));
        summary[16]=double(count(ready.begin(),ready.end(),1));
        summary[17]=double(count(loading.begin(),loading.end(),1));
        memcpy(out[0],summary,sizeof(summary));
        memcpy(out[1],stats,BU*sizeof(stats[0]));
        memcpy(out[2],hist,sizeof(hist));
        for(int j=0;j<n;++j)((double*)out[3])[j]=hosts[j].remaining(time);
        copy(seen.begin(),seen.end(),(double*)out[4]);
        copy(offered.begin(),offered.end(),(double*)out[5]);
        copy(serviced.begin(),serviced.end(),(double*)out[6]);
        copy(traffic.begin(),traffic.end(),(double*)out[7]);
        copy(sent.begin(),sent.end(),(double*)out[8]);
        copy(visits.begin(),visits.end(),(double*)out[9]);
        copy(target.begin(),target.end(),(int*)out[10]);
        for(int j=0;j<n;++j)for(auto& x:hosts[j].tasks)
            ((double*)out[6])[j]+=min(x.left,x.rate*(time-hosts[j].stamp));
        for(auto& f:flows)for(int e:paths[f.path])
            ((double*)out[8])[e]+=min(f.left,f.rate*(time-flowTime));
    }
};
}
#ifdef REBUILD201
API void* create199(void** a,int n,int m,int frames,uint64_t seed,int businesses,int stages){
    if(!a||!a[12]||businesses<1||businesses>sim::MAX_BU||
       stages<businesses||stages>sim::MAX_ST)return nullptr;
    const auto* off=static_cast<const int*>(a[12]);
    if(off[0]!=0||off[businesses]!=stages)return nullptr;
    // Three paired work/size draws per request, including shorter chains.
    // Validate before indexing Request::eps/factor or the S lookahead buffers.
    for(int b=0;b<businesses;++b)
        if(off[b+1]<=off[b]||off[b+1]>off[b]+3)return nullptr;
    return new sim::Sim(a,n,m,frames,seed,businesses,stages);
}
#else
API void* create199(void** a,int n,int m,int frames,uint64_t seed){
    return new sim::Sim(a,n,m,frames,seed);
}
#endif
API const char* step199(sim::Sim* h,const int* x,double t,int flags,void** o){
    try{h->step(x,t,flags,o);return nullptr;}
    catch(const exception& e){static thread_local string msg;msg=e.what();return msg.c_str();}
}
API void drop199(sim::Sim* h){delete h;}
