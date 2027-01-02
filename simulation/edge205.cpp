// REBUILD205. Unit clocks: s, full-node s and MiB. Completion is the last CPU event.
// No episode cost estimation or policy learning in this translation unit.
#include "wire199.hpp"
#include <queue>
#include <cstdint>
#include <cstring>
#include <string>
#include <array>
#include <chrono>
using namespace std;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace sim {
constexpr double INF=1e99;
constexpr int NSTAT=24, NBINS=4096;
constexpr int MAX_BU=16, MAX_ST=80;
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
    double eps[5],factor[5];
    int k,i,node;
    uint64_t arrival;
    double upload,ingress,compute,middle,lower;
    int access;
    array<int,5> execution;
    // Causal prediction for routing only. Neither field reserves resources.
    int localEnd;
    double ready;
};
using Dispatch = int (*)(int,int,const int*,const double*);
using Features = array<double,10>;
using Completed = array<double,16>;
static_assert(sizeof(Features)==10*sizeof(double) && sizeof(Completed)==16*sizeof(double));
struct Timer{
    using Clock=chrono::steady_clock;
    Clock::time_point start;
    double* total;
    Timer(bool on,double& dest):total(on?&dest:nullptr){
        if(total)start=Clock::now();
    }
    void stop(){
        if(total){
            *total+=chrono::duration<double>(Clock::now()-start).count();
            total=nullptr;
        }
    }
    ~Timer(){stop();}
};
struct Note{
    double due;
    int id,kind; // 0 upload, 1 arrival of stage input
    bool operator<(const Note& b)const{
        if(due!=b.due)return due>b.due;
        return kind==b.kind?id>b.id:kind>b.kind;
    }
};
struct Job{ int id; double left,rate; };
struct Host{
    vector<Job> tasks;
    vector<int> inbound;
    double stamp=0,finish=INF,load=0,rate=0;
    int first=-1;
    // Only advance this host when its own set of active jobs changes.
    double remaining(double t)const{return max(0.,load-rate*(t-stamp));}
};
struct Flow{int id,path;double left,rate;};
struct Sim{
    // Per-instance extents, including for the demand stride and packed outputs.
    // A single DLL can serve different catalogues concurrently.
    const int BU,ST;
    int n,m,frames;
    const double *ram,*ssd,*cp,*bw,*prop,*demand,*r,*s,*scale,*work,*data,*inputs;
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
    Dispatch dispatch=nullptr;
    vector<Features> features;
    vector<Completed> completed;
    bool record=false,profile=false;
    bool social=false,ideal=false;
    vector<double> leave;
    vector<int> blockEnd;
    double minSolo[MAX_ST];
    uint64_t arrivals=0;
    vector<int> freeIds,target,ref;
    vector<int> copies[MAX_ST];
    priority_queue<Note> notes;
    RNG rng;
    uint64_t digest=0;
    double stats[MAX_BU][NSTAT]={},hist[NBINS]={},summary[32]={};
    vector<double> dist,seen,offered,serviced,traffic,sent,visits;
    double time=0,arr=INF,flowTime=0,wireEnd=INF,hostEnd=INF,rate=0;
    int frame=-1,finishHost=-1,finishWire=-1;
    long long open=0;
    bool whole=false; // Set only at construction of a whole-service baseline.
    Sim(void** a,int n_,int m_,int frames_,uint64_t seed,int businesses,int stages):
      BU(businesses),ST(stages),
      n(n_),m(m_),frames(frames_),ram((double*)a[0]),ssd((double*)a[1]),
      cp((double*)a[2]),bw((double*)a[3]),prop((double*)a[4]),demand((double*)a[5]),
      r((double*)a[6]),s((double*)a[7]),scale((double*)a[8]),work((double*)a[9]),
      data((double*)a[10]),inputs((double*)a[11]),off((int*)a[12]),
      paths(n*n),capacity(m),inv(paths.size()),tail(ST*n),used(m),tags(m),edgeSum(m),outSum(5*m),
      hosts(n),target(ST*n),ref(ST*n),rng{seed},
      dist(n*BU),seen(n*BU),offered(n),serviced(n),traffic(m),sent(m),visits(ST*n) {
        auto z=(int*)a[13];
        for(int i=0;i<(int)paths.size();++i)for(int e=0;e<m;++e)
            if(z[i*m+e]) paths[i].push_back(e);
        updateCap(0);
    }
    const double* cpu()const{return cp+max(frame,0)*n;}
    // Offline accounting only. The future peak supplies are never used by
    // choose(), never exposed to dispatch, and need not occur simultaneously.
    void offlineFloor(){
        vector<double> peak(n,0.);
        for(int k=0;k<frames;++k)
            for(int j=0;j<n;++j)peak[j]=max(peak[j],cp[k*n+j]);
        for(int i=0;i<ST;++i){
            minSolo[i]=INF;
            for(int j=0;j<n;++j)
                if(ideal || (r[i]<=ram[j]+1.e-9 && s[i]<=ssd[j]+1.e-9))
                    minSolo[i]=min(minSolo[i],work[i*n+j]/peak[j]);
        }
    }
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
            for(int j=0;j<n;++j)if(target[i*n+j])copies[i].push_back(j);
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
        Timer timer(profile&&!a.empty(),summary[25]);
        if(!a.empty())++summary[11];
        double c=cpu()[j],sum=0;
        h.load=0;h.rate=0;h.finish=INF;h.first=-1;
        for(auto& x:a){
            h.load+=x.left;
            x.rate=sqrt(max(x.left,1e-20));
            sum+=x.rate;
        }
        if(!a.empty())for(auto& x:a)x.rate*=c/sum;
        for(int k=0;k<(int)a.size();++k){
            h.rate+=a[k].rate;
            double due=time+a[k].left/a[k].rate;
            if(due<h.finish){h.finish=due;h.first=k;}
        }
        require(abs(h.rate-(a.empty()?0.:c))<1.e-7,"invalid CPU KKT");
        if(j==finishHost){
            hostEnd=INF;finishHost=-1;
            for(int l=0;l<n;++l)if(hosts[l].finish<hostEnd){hostEnd=hosts[l].finish;finishHost=l;}
        }else if(h.finish<hostEnd){hostEnd=h.finish;finishHost=j;}
    }
    void issue(int id){
        auto& q=pool[id];
        int j=q.node;
        require(ref[q.i*n+j]>0,"assignment lost");
        if(record)q.execution[q.i-off[q.k]]=j;
        double w=work[q.i*n+j]*q.size*q.eps[q.i-off[q.k]];
        stats[q.k][7]+=w/cpu()[j];
        stats[q.k][8]+=w;
        offered[j]+=w;
        advanceCpu(j);
        q.stamp=time;
        hosts[j].tasks.push_back({id,w,0});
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
        if(record)q.compute+=time-q.stamp;
        int a=q.i*n+j;
        if(!whole) require(--ref[a]>=0,"negative reference");
        if(q.i+1==off[q.k+1]){
            // A bound request keeps its entire instance through completion,
            // including when D changes the new-request target in between.
            if(whole) for(int r=off[q.k];r<=q.i;++r)
                require(--ref[r*n+j]>=0,"negative whole-service reference");
            finish(id);return;
        }
        q.bytes=data[q.i]*q.size*q.factor[q.i-off[q.k]];
        q.stamp=time;
        ++q.i; stats[q.k][10]+=q.bytes;
        if(whole){
            ++stats[q.k][14]; ++visits[q.i*n+j];
            issue(id);
        }else choose(id);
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
        Timer timer(profile,summary[26]);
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
            if(social)pool[f.id].ready=t+prop[f.path];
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
        if(q.i>off[q.k]){t[12]+=q.bytes;++t[13];}else t[6]+=q.bytes;
        ++t[21];
        q.node=k;q.stamp=time;
        if(social)hosts[k].inbound.push_back(id);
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
        if(social)pool[f.id].ready=time+prop[f.path];
        notes.push({time+prop[f.path],f.id,1});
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
    // Expected work beyond the current stage, conditional on the last
    // proposed contiguous run. Whole-service commitments survive removal.
    // A staged request reconsiders every hop without a reserved CPU share.
    double follow(const Request& q,int j)const{
        double w=0.;
        for(int r=q.i+1;r<=q.localEnd;++r){
            if(!whole&&!target[r*n+j])break;
            w+=work[r*n+j]*q.size;
        }
        return w;
    }
    double socialCost(int j,double w,double lead)const{
        const auto& h=hosts[j];
        const double c=cpu()[j];
        // For two simultaneous jobs and constant capacity, the smaller
        // finishes at (min(w,l)+sqrt(w*l))/c, the larger at (w+l)/c.
        // Subtracting the two solo times leaves this pairwise externality
        // plus self slowdown. Summing pairs is a routing approximation.
        auto pairLoss=[](double a,double b){
            return a>0.&&b>0.?min(a,b)+sqrt(a*b):0.;
        };
        double total=w;
        for(auto& a:h.tasks){
            double l=max(0.,a.left-(time-h.stamp)*a.rate)+follow(pool[a.id],j);
            total+=pairLoss(w,l-a.rate*lead);
        }
        for(int id:h.inbound){
            auto& p=pool[id];
            double l=work[p.i*n+j]*p.size+follow(p,j);
            double delta=(p.ready-time-lead)*c;
            total+=pairLoss(w-max(0.,delta),l+min(0.,delta));
        }
        return total/c;
    }
    int socialChoice(const Request& q,const double* volume){
        const int i=q.i,last=off[q.k+1]-1;
        int dest=-1;
        double best=INF,lead[5]={};
        // Earliest solo prefix estimate for suffix releases. Only the
        // current action knows its actual incoming volume and origin.
        for(int r=i;r<last;++r)lead[r+1-i]=lead[r-i]+minWork[r]*q.size;
        for(int r=last;r>=i;--r){
            for(int j:copies[r]){
                const int index=r*n+j;
                // leave[r,j] is the cheapest continuation that changes host
                // after r. Staying local is represented by a longer block.
                leave[index]=r==last?0.:INF;
                if(!whole&&r<last){
                    for(int k:copies[r+1])if(k!=j){
                        double sub=tail[(r+1)*n+k];
                        if(sub<leave[index])leave[index]=min(leave[index],
                            sub+transit(j,k,volume[r+1-i],r+1-i));
                    }
                }
                if(whole&&r>i)continue;
                const double in=r==i?transit(q.node,j,q.bytes,0):0.;
                double w=0.,base=0.,rest=0.;
                tail[index]=INF;
                for(int end=r;end<=last&&target[end*n+j];++end){
                    w+=work[end*n+j]*q.size;
                    double after=leave[end*n+j];
                    if(after>=tail[index])continue;
                    double cost=socialCost(j,w,in+lead[r-i]);
                    if(cost+after<tail[index]){
                        tail[index]=cost+after;
                        base=cost;rest=after;
                        if(r==i)blockEnd[j]=end;
                    }
                }
                if(r==i){
                    double score=in+tail[index];
                    if(dispatch)features.push_back({score,in,base,rest,
                        work[index]*q.size/cpu()[j],hosts[j].remaining(time)/cpu()[j],
                        cpu()[j],q.bytes,q.size,double(q.node==j)});
                    if(score<best){best=score;dest=j;}
                }
            }
        }
        return dest;
    }
    void choose(int id){
        Timer timer(profile,summary[27]);
        ++summary[12];
        auto& q=pool[id];
        const int i=q.i;
        require(!copies[i].empty(),"missing stage");
        int dest=-1;
        double best=INF;
        const double x=q.size;
        const int last=off[q.k+1]-1;
        if(dispatch)features.clear();
        // Layer 0 knows the incoming size, later ones use conditional means.
        double volume[5]={q.bytes};
        for(int z=i;z<last;++z)volume[1+z-i]=data[z]*x;
        for(auto& f:flows){
            double left=max(0.,f.left-f.rate*(time-flowTime));
            for(int z=0;z<=last-i;++z){
                double charge=min(left,sqrt(volume[z]*left));
                for(int e:paths[f.path])outSum[m*z+e]+=charge;
            }
        }
        // Every reachable suffix ends at the final computation.
        if(social)dest=socialChoice(q,volume);
        else for(int r=last;r>=i;--r){
            const int z=r-i;
            for(int j:copies[r]){
                double w=work[r*n+j]*x;
                // Causal dispatch estimate only. All subsequent decisions
                // are re-evaluated. No independent per-job speed ceiling.
                const auto& h=hosts[j];
                double c=cpu()[j], base=w/c;
                if(!h.tasks.empty()){
                    double lead=0.;
                    for(int k=i;k<r;++k)
                        lead+=(whole?work[k*n+j]/c:minWork[k])*x;
                    for(auto& a:h.tasks){
                        double l=max(0.,a.left-(time-h.stamp+lead)*a.rate);
                        base+=min(l,sqrt(w*l))/c;
                    }
                }
                double rest=0.;
                if(whole && r<last)rest=tail[(r+1)*n+j];
                else if(r<last){
                    rest=INF;
                    for(int k:copies[r+1]){
                        double sub=tail[(r+1)*n+k];
                        if(sub<rest)rest=min(rest,sub+transit(j,k,volume[z+1],z+1));
                    }
                }
                tail[r*n+j]=base+rest;
                if(r==i){
                    const double inbound=transit(q.node,j,q.bytes,0);
                    double eta=base+rest+inbound;
                    if(dispatch)features.push_back({eta,inbound,base,rest,w/c,
                        h.remaining(time)/c,c,q.bytes,x,double(q.node==j)});
                    if(eta<best){best=eta;dest=j;}
                }
            }
        }
        for(auto& f:flows)for(int e:paths[f.path])
            for(int z=0;z<=last-i;++z)outSum[m*z+e]=0.;
        if(dispatch){
            dest=dispatch(i,int(copies[i].size()),copies[i].data(),features.front().data());
            require(binary_search(copies[i].begin(),copies[i].end(),dest),
                    "Agent-S selected an unavailable replica");
        }
        require(dest>=0,"S no valid decision");
        if(social)q.localEnd=blockEnd[dest];
        ++stats[q.k][14]; ++visits[i*n+dest];
        for(int r=i;r<=(whole?last:i);++r)++ref[r*n+dest];
        timer.stop();
        if(dest==q.node)issue(id);else transfer(id,q.node,dest);
    }
    void finish(int id){
        auto& q=pool[id];
        auto row=stats[q.k];
        double dur=time-q.entry;
        if(record){
            completed.push_back({double(q.arrival),double(q.k),q.entry,
                q.upload,q.ingress,q.compute,q.middle,time,q.lower});
            auto& row=completed.back();
            copy(q.execution.begin(),q.execution.end(),row.begin()+9);
            row[14]=q.access;
            row[15]=q.size;
        }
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
        if(e.kind==0)choose(e.id);
        else{
            auto& q=pool[e.id];
            auto st=stats[q.k];
            st[5]+=time-q.stamp;
            st[q.i==off[q.k]?19:20]+=time-q.stamp;
            if(record)(q.i==off[q.k]?q.ingress:q.middle)+=time-q.stamp;
            if(social){
                auto& in=hosts[q.node].inbound;
                auto it=find(in.begin(),in.end(),e.id);
                require(it!=in.end(),"missing inbound assignment");
                *it=in.back();in.pop_back();
            }
            issue(e.id);
        }
    }
    void install(const int* x){
        if(ideal)require(all_of(x,x+ST*n,[](int bit){return bit==1;}),
                         "ideal diagnostic requires every position");
        if(whole)for(int b=0;b<BU;++b)
            for(int i=off[b]+1;i<off[b+1];++i)
                require(equal(x+off[b]*n,x+(off[b]+1)*n,x+i*n),"incomplete whole service");
        if(frame>=0 && equal(target.begin(),target.end(),x))return;
        for(int i=0;i<ST;++i){
            int cover=0;
            for(int j=0;j<n;++j){
                int k=i*n+j;require(x[k]==0||x[k]==1,"nonbinary X");cover+=x[k];
            }
            require(cover>0,"uncovered stage");
        }
        for(int j=0;j<n;++j){
            double mr=0,ms=0;
            for(int i=0;i<ST;++i)if(x[i*n+j]||ref[i*n+j]){mr+=r[i];ms+=s[i];}
            require(ideal||(mr<=ram[j]+1.e-9&&ms<=ssd[j]+1.e-9),"illegal target");
        }
        ++summary[13];
        copy(x,x+ST*n,target.begin());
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
        q.k=b;q.node=h;q.i=off[b];q.entry=time;
        double u=rng.u();
        q.size=u<.5?.5+sqrt(.5*u):1.5-sqrt(.5*(1-u));
        q.size*=scale[(frame/3)*n*BU+slot];
        for(int k=0;k<5;++k){q.eps[k]=.85+.3*rng.u();q.factor[k]=.8+.4*rng.u();}
        q.bytes=q.size*inputs[b];
        double ul=q.bytes*(8.*1048576.e-6)/(20+60*rng.u());
        q.stamp=time+ul;
        if(record){
            q.arrival=arrivals++;
            q.upload=ul;
            q.ingress=q.compute=q.middle=0;
            q.access=h;
            q.execution.fill(-1);
            q.lower=ul;
            for(int i=off[b];i<off[b+1];++i)
                q.lower+=minSolo[i]*q.size*q.eps[i-off[b]];
        }
        notes.push({q.stamp,id,0});
        auto st=stats[b];
        ++st[0];st[3]+=ul;st[22]+=q.bytes;
        double lower=ul; // optimistic at arrival frame only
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
        for(int i=0;i<ST;++i){
            minWork[i]=INF;
            for(int j=0;j<n;++j)minWork[i]=min(minWork[i],work[i*n+j]/cpu()[j]);
        }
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
                require(open==0,"unfinished request");break;
            }
            if(!drain)nextTime=min(change,nextTime);
            require(nextTime>=time&&nextTime<INF,"time order");
            summary[0]+=open*(nextTime-time);
            time=nextTime;
            ++summary[14];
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
        if(x)install(x);
        run(end,false);
        if(flags&2){arr=INF;run(end,true);}
        summary[1]=double(open);
        summary[4]=time;
        summary[5]=double(count_if(ref.begin(),ref.end(),[](int a){return a>0;}));
        summary[6]=double(digest>>32);
        summary[7]=double(digest&0xffffffff);
        summary[15]=double(count(target.begin(),target.end(),1));
        copy(ref.begin(),ref.end(),(int*)out[11]);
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
API int bindWhole205(sim::Sim* h){
    if(!h||h->frame!=-1)return 0;
    h->whole=true;
    return 1;
}
API int configure207(sim::Sim* h,int flags,sim::Dispatch dispatch){
    if(!h||h->frame!=-1)return 0;
    h->record=flags&1;
    h->profile=flags&2;
    if(h->record)h->offlineFloor();
    h->dispatch=dispatch;
    return 1;
}
API int configure208(sim::Sim* h,int flags,sim::Dispatch dispatch){
    if(!h||h->frame!=-1)return 0;
    h->social=flags&4;
    h->ideal=flags&8;
    h->summary[28]=h->social;
    h->summary[29]=h->ideal;
    if(h->social){
        h->leave.resize(h->tail.size());
        h->blockEnd.resize(h->n);
    }
    return configure207(h,flags,dispatch);
}
API int requests207(sim::Sim* h,double* dest,size_t elements){
    if(!h||!h->record||h->completed.size()*16!=elements)return 0;
    if(elements)memcpy(dest,h->completed.data(),elements*sizeof(double));
    return 1;
}
API void* create205(void** a,int n,int m,int frames,uint64_t seed,int businesses,int stages){
    if(!a||!a[12]||businesses<1||businesses>sim::MAX_BU||
       stages<businesses||stages>sim::MAX_ST)return nullptr;
    const auto* off=static_cast<const int*>(a[12]);
    if(off[0]!=0||off[businesses]!=stages)return nullptr;
    // Five paired work/size draws per request, including shorter chains.
    // Validate before indexing Request::eps/factor or the S lookahead buffers.
    for(int b=0;b<businesses;++b)
        if(off[b+1]<=off[b]||off[b+1]>off[b]+5)return nullptr;
    return new sim::Sim(a,n,m,frames,seed,businesses,stages);
}
API const char* step205(sim::Sim* h,const int* x,double t,int flags,void** o){
    try{h->step(x,t,flags,o);return nullptr;}
    catch(const exception& e){static thread_local string msg;msg=e.what();return msg.c_str();}
}
API void drop205(sim::Sim* h){delete h;}
