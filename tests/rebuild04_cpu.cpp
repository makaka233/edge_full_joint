// No environment steps. Cross-check the fast path against the old CPU loops.
#define FAST_ENGINE_LIBRARY
#include "../simulation/native/native_exact.cpp"

namespace {
void require(bool ok,const char* why){
    if(!ok)throw runtime_error(why);
}

double reference_insert(Resource& r,double now,Job incoming){
    for(auto& j:r.jobs){
        double amount=min(j.remaining,max(0.,now-r.last)*j.rate);
        j.remaining-=amount;
        kahan(r.served,r.served_comp,amount);
    }
    r.last=now;
    r.jobs.push_back(incoming);
    double sum=0.,first=numeric_limits<double>::infinity();
    for(auto& j:r.jobs){
        j.rate=1./(1.+j.remaining/CPU_REFERENCE_WORK);
        sum+=j.rate;
    }
    for(auto& j:r.jobs)j.rate=r.cap*j.rate/sum;
    for(const auto& j:r.jobs)first=min(first,j.remaining/j.rate);
    return first;
}

void compare_queue(Engine& e,int node,int count){
    auto& r=e.resources[node];
    r.jobs.clear();
    for(int i=0;i<count;++i)
        r.jobs.push_back({i,i,0,WORK[i%STAGE_COUNT],0.});
    e.now=r.last=7200.;
    e.allocate(node);
    e.now+=e.cpu_totals[node].first_finish*0.25;
    Job next{count,count,0,0.1,0.};
    Resource reference=r;
    double first=reference_insert(reference,e.now,next);
    e.allocate(node,&next);
    require(r.served==reference.served && r.served_comp==reference.served_comp,
            "settlement order changed");
    require(r.jobs.size()==reference.jobs.size() && e.cpu_totals[node].first_finish==first,
            "job count or next completion changed");
    for(size_t i=0;i<r.jobs.size();++i){
        auto& a=r.jobs[i];
        auto& b=reference.jobs[i];
        require(a.remaining==b.remaining && a.rate==b.rate && a.id==b.id,"job changed");
    }
    double fast=0.;
    require(!e.fixed_work(node,first,fast),"must rescan at completion");
    int hits=0;
    for(int i=0;i<64;++i){
        const double dt=first*i/64.;
        if(!e.fixed_work(node,dt,fast))continue;
        double full=0.;
        for(const auto& j:r.jobs)full+=max(0.,j.remaining-j.rate*dt);
        require(float(fast/20.)==float(full/20.),"fixed S queue feature differs");
        ++hits;
    }
    require(count<63 ? hits==0 : hits>0,"unexpected queue threshold");
}

void compare_dispatch(Engine& e){
    // Find equal capacity and equal path cost from at least one source.
    e.requests.resize(1);
    e.requests[0].id=0;
    e.requests[0].service=0;
    e.requests[0].stage=LEN[0]-1;
    const int stage=STAGES[START[0]+LEN[0]-1];
    int a=-1,b=-1,tied_source=-1;
    for(int src=0;src<32 && a<0;++src)
        for(int i=0;i<32 && a<0;++i)
            for(int j=i+1;j<32;++j)
                if(CPU[i]==CPU[j] && PATH_TIME[src][i]==PATH_TIME[src][j]){
                    a=i;b=j;tied_source=src;
                    break;
                }
    require(a>=0,"expected two equally distant hosts");
    e.eligible[stage][a]=e.eligible[stage][b]=1;
    compare_queue(e,a,4096);
    compare_queue(e,b,4096);
    auto saved=e.cpu_totals;
    for(int src=0;src<32;++src){
        e.requests[0].src=src;
        e.cpu_totals=saved;
        int fast=e.pick(0,stage);
        e.cpu_totals={};
        require(fast==e.pick(0,stage),"fixed S destination changed");
        if(src==tied_source)require(fast==a,"tie order changed");
    }
    // Put work/20 exactly halfway between adjacent floats at 1.
    auto& r=e.resources[a];
    r.jobs.assign(64,Job{0,0,0,(1.+ldexp(1.,-24))*20./64.,0.});
    e.allocate(a);
    double work=0.;
    require(!e.fixed_work(a,0.,work),"ambiguous rounding must fall back");
    e.settle(a);
    require(e.cpu_totals[a].first_finish<0.,"stale summary after settlement");
}
}

int main(){
    Engine engine;
    for(int n:{1,62,63,64,1024,65536})compare_queue(engine,1,n);
    compare_dispatch(engine);
    cout<<"PASS CPU settlement, rates, completion, float bounds and fixed S dispatch\n";
}
