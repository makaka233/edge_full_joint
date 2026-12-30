#include "rates.hpp"
#include "world.hpp"
#include "control.hpp"
#include <memory>
#include <sstream>
using namespace e197;
namespace {
struct Flow { Job* q;int j,i;bool boot;int io=0; };
struct Alarm {
    double at; int type; Job* q; uint64_t order;
    bool operator<(const Alarm&o)const{return at>o.at||(at==o.at && order>o.order);}
};
template<class T> void drop(std::vector<T>& a,int k){if(k!=int(a.size()-1))a[k]=std::move(a.back());a.pop_back();}
template<class T> void arr(std::ostream& o,const T& x){
    o<<"[";bool sep=false;for(auto& a:x){ if(sep)o<<",";sep=true;o<<a;}o<<"]";
}
struct Engine{
    World& w;View& v; int n;
    Stats st;
    double now=0,netTime=0,netEnd=INFINITY;
    int netNext=-1;
    std::string mode;
    std::ofstream log, decisions;
    std::mt19937_64 requests,marks;
    std::priority_queue<Alarm> alarms;
    uint64_t alarmID=0;
    std::vector<CPU> host;
    std::vector<std::deque<Job*>> backlog;
    Real waitingWork;
    long double memwait=0;
    long long evicted=0;
    int waitingPeak=0;
    double preMB=0;
    long long preInstall=0;
    std::ifstream external;
    // A producer retains its output locally until the selected receiver can
    // reserve a staging buffer. Before stage 0 the producer is the gateway.
    struct Pending{Job* q;int dest;};
    std::vector<std::array<std::deque<Pending>,3>> spool;
    std::vector<int> wake;
    std::vector<bool> marked;
    Real ingress,reserved;
    double peakCredit=0,largest=0;
    long double blockedArea=0;
    long long delayed=0;
    std::vector<std::vector<Instance>> ins;
    std::vector<Flow> net;
    Mat routes,places;
    Real left,rates,busy,calc,calcUsed,calcSupply,bytes,bytesUsed,bytesSupply,frameIn;
    Real ram,disk,buffer,queueDisk;
    std::vector<Rows> suffix;
    std::vector<int> category;
    int occupancy=0;
    long double ioArea=0,ioMB=0;
    Real sink;
    long long tileReads=0, commits=0;
    double cpuError=0;
    int frame=0;
    double end,arrive=INFINITY,lambda=0;
    Real cdf;
    std::string prefix;
    Engine(World& world,const std::string& how,const std::string& p):
        w(world),v(world.v),n(v.n),mode(how),log(p+".frames"),decisions(p+".actions"),
        requests(w.seed^0xe4b7cd9ULL),marks(w.seed^0x4b2039ULL),
        host(n),backlog(n),waitingWork(n),ins(n,std::vector<Instance>(I)),places(I),busy(v.link.size()),
        calc(n),calcUsed(n),calcSupply(n),bytes(v.link.size()),bytesUsed(bytes),bytesSupply(bytes),
        frameIn(n*B),ram(n),disk(n),buffer(n),queueDisk(n),
        suffix(n,Rows(I,Real(n))),category(I),end(w.frames*step),prefix(p){
        check(log.good()&&decisions.good(),"cannot write evidence");sink.assign(n,0.);
        if(mode=="replay")external.open(prefix+".matrix");
        ingress.assign(n,0);reserved.assign(n,0);
        spool.resize(n);marked.assign(n,false);
        for(double size:v.in)largest=std::max(largest,size);
        for(double size:v.out)largest=std::max(largest,size);
        largest=std::max(largest,w.archive);
        check(3*largest<8192*Mi,"insufficient forwarding space");
        for(int b=0;b<B;b++) for(int i=first[b];i<first[b+1];i++)category[i]=b;
        log<<std::setprecision(14);decisions<<std::setprecision(14);
    }
    double rand01(std::mt19937_64& gen){return ((gen()>>12)+0.5)/4503599627370496.;}
    void alarm(Job*q,double at,int type){alarms.push({at,type,q,++alarmID});}
    void audit(int j){
        st.peakMem=std::max(st.peakMem,(ram[j]+buffer[j])/(v.ram[j]+2048));
        st.peakDisk=std::max(st.peakDisk,(disk[j]+queueDisk[j])/(v.ssd[j]+8192));
        check(ram[j]<=v.ram[j]+1e-5&&disk[j]<=v.ssd[j]+1e-5&&buffer[j]<=2048.0001&&queueDisk[j]<=8192.0001,"host budget");
    }
    void ticknet(){
        double dt=now-netTime;
        if(dt>0) for(size_t k=0;k<net.size();k++){
            double u=std::min(left[k],dt*rates[k]);left[k]-=u;
            for(int e:routes[k]){bytesUsed[e]+=u;busy[e]=std::max(0.,busy[e]-u);}
        }
        netTime=now;
    }
    void solve(){
        netEnd=INFINITY;netNext=-1;
        if(net.empty()){rates.clear();return;}
        for(auto& z:left)z=std::max(z,1.e-12);
        double gap=solve_flows(v.link,routes,left,rates);
        check(gap<=1.e-8&&std::isfinite(gap),"wire KKT gap");
        st.peakGap=std::max(st.peakGap,gap);
        for(size_t k=0;k<net.size();k++){
            check(rates[k]>0&&std::isfinite(rates[k]),"wire rate");
            double t=now+left[k]/rates[k];if(t<netEnd){netEnd=t;netNext=k;}
        }
    }
    void send(Flow f,std::vector<int> path,double size){
        ticknet();
        for(int e:path){bytes[e]+=size;busy[e]+=size;}
        routes.emplace_back(std::move(path));net.push_back(f);left.push_back(size);
        solve();
    }
    double scanCap(int j)const{return 51200.*v.cpu[7][j]/(1048576.*384*4/1.e6);}
    void cpuSolve(int j){
        CPU& h=host[j];h.solve(v.cores[j],v.par,scanCap(j));
        if(h.q.empty())return;
        double used=0,limit=0,maxscan=0,scan=0;
        for(size_t k=0;k<h.q.size();k++){
            double hi=v.par[h.q[k]->i];limit+=hi;used+=h.rate[k];
            if(h.q[k]->i==7){maxscan+=hi;scan+=h.rate[k];}
            check(h.rate[k]<=hi+1e-8,"task parallelism");
        }
        check(scan<=scanCap(j)+1e-8,"scan bandwidth");
        cpuError=std::max(cpuError,std::abs(std::min(limit-maxscan+std::min(scanCap(j),maxscan),v.cores[j])-used));
        if(cpuError>=1.e-7)throw std::runtime_error("CPU capacity residual "+std::to_string(cpuError)+" at "+std::to_string(now));
    }
    void run(Job*q){
        int j=q->j,i=q->i;
        auto& a=ins[j][i];
        if(!a.ready){a.queue.push_back(q);queueDisk[j]+=payload(q)/Mi;audit(j);return;}
        st.boot+=now-q->since;q->since=now;
        if(!backlog[j].empty()||buffer[j]+v.scratch[i]+payload(q)/Mi>2048.){
            backlog[j].push_back(q);waitingWork[j]+=v.cpu[i][j]*q->scale;
            queueDisk[j]+=payload(q)/Mi;waitingPeak=std::max(waitingPeak,int(backlog[j].size()));audit(j);return;
        }
        enter(q);
    }
    void enter(Job*q){
        int j=q->j,i=q->i;
        if(!q->read)buffer[j]+=v.scratch[i]+payload(q)/Mi;
        audit(j);
        if(i==15&&!q->read){
            st.cpu+=now-q->since;q->since=now;
            q->read=true;tileReads++;ioMB+=w.tile;
            send({q,j,i,false,1},{w.readIO[j]},w.tile);return;
        }
        auto& h=host[j];h.tick(now,calcUsed[j]);
        double work=v.cpu[i][j]*q->scale;calc[j]+=work;
        h.backlog+=work;h.q.push_back(q);h.w.push_back(work);
        q->read=false;
        cpuSolve(j);st.jobs++;
    }
    double payload(Job*q)const{
        return q->scale*(q->i==first[q->b]?v.in[q->b]:v.out[q->i-1]);
    }
    void advance(int j){
        // Old pinned work always finishes. Pending replicas are allocated only
        // when every displaced resident on this host has released its memory.
        bool blocked=false;
        for(auto& a:ins[j])if(!a.wanted&&a.resident){
            if(a.pins||a.loading){blocked=true;continue;}
            a.ready=a.resident=false;a.lru=now;ram[j]-=v.mem[&a-ins[j].data()];
        }
        if(blocked)return;
        for(int i=0;i<I;i++){
            auto& a=ins[j][i];if(!a.wanted||a.resident)continue;
            while(!a.cached&&disk[j]+v.disk[i]>v.ssd[j]+1e-6){
                int k=-1;
                for(int m=0;m<I;m++){
                    auto& u=ins[j][m];
                    if(u.cached&&!u.wanted&&!u.resident&&(k<0||u.lru<ins[j][k].lru))k=m;
                }
                check(k>=0,"disk release");auto& ev=ins[j][k];
                ev.cached=false;disk[j]-=v.disk[k];evicted++;
            }
            a.resident=a.loading=true;ram[j]+=v.mem[i];st.installs++;
            if(a.cached){
                st.hit++;
                send({nullptr,j,i,true},{w.readIO[j]},std::max(0.001,std::min(v.image[i],v.mem[i])*Mi));
            }else{
                disk[j]+=v.disk[i];st.pulls++;st.bootBytes+=v.image[i]*Mi;
                auto p=v.path[0][j];p.push_back(w.originIO);p.push_back(w.writeIO[j]);
                send({nullptr,j,i,true},std::move(p),v.image[i]*Mi);
            }
            audit(j);
        }
    }
    void finishNet(){
        ticknet();int k=netNext;auto f=net[k];
        for(int e:routes[k]){bytesUsed[e]+=left[k];busy[e]=std::max(0.,busy[e]-left[k]);}
        drop(net,k);drop(routes,k);drop(left,k);solve();
        if(f.boot){
            auto& a=ins[f.j][f.i];a.ready=true;a.cached=true;a.loading=false;a.lru=now;
            for(Job*q:a.queue){queueDisk[f.j]-=payload(q)/Mi;run(q);}
            a.queue.clear();advance(f.j);
        }else if(f.io){
            Job* q=f.q;ioArea+=now-q->since;q->since=now;
            if(f.io==1)enter(q);
            else {
                alarm(q,now+v.lat[f.j][q->entry],2);
            }
        }else{
            auto q=f.q;
            int to=q->i==first[q->b+1]?q->entry:q->j;
            alarm(q,now+v.lat[f.j][to],1);
        }
    }
    double route(int a,int b,double mb,bool load)const{
        if(a==b)return 0;
        double t=0;
        for(int e:v.path[a][b])t=std::max(t,(mb+(load?busy[e]:0))/v.link[e]);
        return t+v.lat[a][b];
    }
    void plan(){
        for(int src=0;src<n;src++)for(int i=I-1;i>=0;i--){
            bool last=i+1==first[category[i]+1];
            for(int j:places[i]){
                auto& x=suffix[src][i][j];x=INFINITY;
                if(last)x=route(j,src,v.out[i],false);
                else for(int k:places[i+1]){
                    double z=route(j,k,v.out[i],false)+v.cpu[i+1][k]/std::min(v.cores[k],v.par[i+1])+suffix[src][i+1][k];
                    x=std::min(x,z);
                }
            }
        }
    }
    double lag(int j,int i)const{
        auto& a=ins[j][i];if(a.ready)return 0;
        if(a.loading)for(size_t k=0;k<net.size();k++)if(net[k].boot&&net[k].i==i&&net[k].j==j)
            return left[k]/rates[k];
        return host[j].backlog/v.cores[j]+v.image[i]*Mi/v.link[w.writeIO[j]];
    }
    int choose(Job*q,int prev){
        double val=INFINITY;int j=-1;int i=q->i;
        for(int k:places[i]){
            host[k].tick(now,calcUsed[k]);
            double comm=route(prev,k,payload(q),true);
            auto& c=host[k];double own=q->scale*v.cpu[i][k];
            double isolated=own/std::min(v.cores[k],v.par[i]);
            double delay=std::max(comm,lag(k,i));
            double wait=std::max(0.,(c.backlog+waitingWork[k]+own)/v.cores[k]-delay-isolated);
            if(i==7){
                double scan=own;
                for(size_t z=0;z<c.q.size();z++)if(c.q[z]->i==7)scan+=c.w[z];
                wait=std::max(wait,scan/scanCap(k)-delay-isolated);
            }
            double t=delay+isolated+wait+q->scale*suffix[q->entry][i][k];
            if(t<val){val=t;j=k;}
        }
        return j;
    }
    void finish(Job*q){
        const double t=now-q->time;
        st.total+=t;st.cost[q->b]+=t;st.served[q->b]++;st.done++;
        st.longest=std::max(st.longest,t);st.samples.push_back(t);
        st.over+=(t>1);occupancy--;delete q;
    }
    void dispatch(Job*q){
        ticknet();
        const int prev=q->j;
        bool last=q->i==first[q->b+1];
        int k=last?q->entry:choose(q,prev);check(k>=0,"missing stage");
        if(!last){
            auto& a=ins[k][q->i];check(a.wanted,"S outside X");a.pins++;a.lru=now;
            st.chosen++;hashadd(st.assigned,q->id*65537+q->i*256+k);
        }
        q->since=now;
        if(last){relinquish(q);forward(q,k);return;}
        int depth=q->i-first[q->b];
        if(!spool[k][depth].empty()||!fits(q,k))spool[k][depth].push_back({q,k});
        else forward(q,k);
    }
    void relinquish(Job*q){
        int j=q->reserved_at;
        if(j>=0){
            reserved[j]-=q->reserved_mb;q->reserved_at=-1;q->reserved_mb=0;
            if(!marked[j]&&(!spool[j][0].empty()||!spool[j][1].empty()||!spool[j][2].empty())){
                marked[j]=true;wake.push_back(j);
            }
        }else ingress[q->entry]-=v.in[q->b];
    }
    double needed(Job*q)const{
        return std::max(payload(q),q->i==21?w.archive:v.out[q->i]);
    }
    bool fits(Job*q,int k)const{
        // Leave a single packet-equivalent object for each deeper stage.
        // All remaining bytes are pooled and there is no task-count cap.
        double headroom=(2-(q->i-first[q->b]))*largest;
        return reserved[k]+needed(q)-(q->reserved_at==k?q->reserved_mb:0.)+headroom<=8192*Mi;
    }
    void forward(Job*q,int k){
        const int prev=q->j;bool last=q->i==first[q->b+1];
        if(!last){
            blockedArea+=now-q->since;delayed+=now>q->since;
            relinquish(q);
            q->reserved_at=k;q->reserved_mb=needed(q);reserved[k]+=q->reserved_mb;
            peakCredit=std::max(peakCredit,reserved[k]);
            check(reserved[k]<=8192*Mi+1.e-6,"staging credit");
        }
        q->j=k;q->since=now;
        if(k==prev){if(last)finish(q);else run(q);return;}
        const double mb=payload(q);
        st.flows++;st.wireBytes+=mb;
        if(!last&&q->i>first[q->b])st.between+=mb;
        send({q,prev,q->i,false},v.path[prev][k],mb);
    }
    void finishCPU(int j){
        auto& h=host[j];h.tick(now,calcUsed[j]);int k=h.next;Job*q=h.q[k];
        h.backlog=std::max(0.,h.backlog-h.w[k]);calcUsed[j]+=h.w[k];
        buffer[j]-=v.scratch[q->i]+payload(q)/Mi;drop(h.q,k);drop(h.w,k);cpuSolve(j);
        while(!backlog[j].empty()){
            Job* next=backlog[j].front();
            if(buffer[j]+v.scratch[next->i]+payload(next)/Mi>2048.)break;
            backlog[j].pop_front();waitingWork[j]-=v.cpu[next->i][j]*next->scale;
            queueDisk[j]-=payload(next)/Mi;memwait+=now-next->since;enter(next);
        }
        auto& a=ins[j][q->i];a.pins--;if(!a.wanted)advance(j);
        st.cpu+=now-q->since;q->i++;
        if(q->i==22){
            auto path=v.path[j][q->entry];path.push_back(w.writeIO[q->entry]);
            q->since=now;ioMB+=w.archive;
            send({q,j,21,false,2},std::move(path),w.archive);
        }else dispatch(q);
    }
    void signal(){
        auto a=alarms.top();alarms.pop();Job*q=a.q;
        if(!a.type){
            st.source+=now-q->time;
            hashadd(st.uploaded,q->id);hashadd(st.uploaded,uint64_t(now*1.e8));
            ingress[q->entry]+=v.in[q->b];
            check(ingress[q->entry]+sink[q->entry]<=1920000,"ingress journal capacity");
            dispatch(q);
        }else if(a.type==2){
            ioArea+=now-q->since;commits++;sink[q->entry]+=w.archive;
            check(sink[q->entry]+ingress[q->entry]<=1920000,"archive sink capacity");
            dispatch(q);
        }else{
            st.wire+=now-q->since;q->since=now;
            if(q->i==first[q->b+1])finish(q);else run(q);
        }
    }
    void release(){
        while(!wake.empty()){
            int j=wake.back();wake.pop_back();
            for(int level=2;level>=0;--level){
                auto& lane=spool[j][level];
                while(!lane.empty()&&fits(lane.front().q,j)){
                    auto item=lane.front();lane.pop_front();
                    forward(item.q,item.dest);
                }
            }
            marked[j]=false;
        }
    }

    void nextRequest(){
        arrive=lambda>0?now-std::log(rand01(requests))/lambda:INFINITY;
    }
    void generate(){
        const int h=std::upper_bound(cdf.begin(),cdf.end(),rand01(requests)*lambda)-cdf.begin();
        int b=h/n, j=h%n;
        check(b<B,"source");
        // One representative transaction per operator profile. External uplink
        // throughput is a per-request nuisance variable, never a shared queue.
        double uplink=std::exp(std::log(15.)+std::log(5.)*rand01(marks));
        double at=now+v.in[b]*8/uplink;
        Job*q=new Job{b,j,first[b],j,uint64_t(++st.created),now,at,1.,now,0};
        st.counts[b]++;frameIn[h]++;occupancy++;st.peak=std::max(st.peak,occupancy);
        hashadd(st.inputs,h);hashadd(st.inputs,uint64_t(now*1.e8));hashadd(st.inputs,uint64_t(at*1.e8));
        alarm(q,at,0);nextRequest();
    }
    void matrix(){
        v.cache.assign(I,std::vector<int>(n));
        for(int i=0;i<I;i++)for(int j=0;j<n;j++)v.cache[i][j]=ins[j][i].cached;
        w.observe();
        Mat x;
        if(mode=="replay"){
            x=Mat(I,std::vector<int>(n));
            for(auto& row:x)for(auto& z:row)check(bool(external>>z),"missing replay matrix");
        }else if(mode=="hold"&&frame>0)x=v.prev;
        else x=deploy(v,mode=="hold"?"joint":mode);
        check(legal197(v,x),"infeasible");
        int changed=0;
        for(int i=0;i<I;i++){
            places[i].clear();
            for(int j=0;j<n;j++){
                changed+=x[i][j]!=v.prev[i][j];
                if(x[i][j])places[i].push_back(j);
                auto& a=ins[j][i];check((!a.wanted||a.resident)||x[i][j],"unsettled admission");
                a.wanted=x[i][j];
            }
        }
        v.prev=x;
        for(int j=0;j<n;j++)advance(j);
        decisions<<"{\"frame\":"<<frame<<",\"changes\":"<<changed<<",\"open\":"<<occupancy<<",\"x\":[";
        for(int i=0;i<I;i++){if(i)decisions<<",";arr(decisions,x[i]);}
        decisions<<"],\"demand\":[";
        for(int b=0;b<B;b++){if(b)decisions<<",";arr(decisions,v.demand[b]);}
        decisions<<"],\"available\":";arr(decisions,v.cores);decisions<<"}\n";
        decisions.flush();
    }
    void boundary(){
        ticknet();
        for(int j=0;j<n;j++)host[j].tick(now,calcUsed[j]);
        if(frame){
            w.history.erase(w.history.begin());w.history.push_back(frameIn);
            st.peakFrame=std::max(st.peakFrame,occupancy);
            log<<"{\"frame\":"<<frame-1<<",\"count\":"<<st.created<<",\"done\":"<<st.done
                <<",\"active\":"<<occupancy<<",\"area\":"<<st.area<<",\"input_hash\":"<<st.inputs<<",\"arrivals\":";
            arr(log,frameIn);log<<",\"cpu_work\":";arr(log,calc);log<<",\"cpu_sup\":";arr(log,calcSupply);
            log<<",\"link_MB\":";arr(log,bytes);log<<"}\n";log.flush();
        }
        if(frame==w.frames){arrive=INFINITY;frame++;return;}
        v.cores=w.avail[frame];
        for(int j=0;j<n;j++){calcSupply[j]+=step*v.cores[j];cpuSolve(j);}
        for(size_t i=0;i<bytes.size();i++)bytesSupply[i]+=v.link[i]*step;
        if(frame%24==0)matrix();
        plan();
        cdf.clear();lambda=0;
        for(auto& row:w.actual[frame])for(double r:row){lambda+=r;cdf.push_back(lambda);}
        frameIn.assign(B*n,0);nextRequest();frame++;
    }
    void result(double secs,double prep){
        long long expected=0;
        for(int b=0;b<B;b++)expected+=(first[b+1]-first[b])*st.counts[b];
        check(st.done==st.created&&st.served==st.counts&&occupancy==0&&st.jobs==expected&&st.chosen==expected,"request ledger");
        for(int j=0;j<n;++j){
            check(std::abs(ingress[j])<1.e-4&&std::abs(reserved[j])<1.e-4&&
                  std::abs(queueDisk[j])<1.e-4&&std::abs(buffer[j])<1.e-4,"residual staging");
        }
        check(st.done>0,"no requests");
        double aErr=std::abs(double(st.area-st.total))/std::max(1.,double(st.total));
        check(commits==st.counts[7]&&tileReads==st.counts[5],"I/O count");
        double tErr=std::abs(double(st.total-st.cpu-st.source-st.boot-st.wire-ioArea-blockedArea))/std::max(1.,double(st.total));
        double wErr=0;
        for(int j=0;j<n;j++)wErr=std::max(wErr,std::abs(calc[j]-calcUsed[j])/std::max(1.,calc[j]));
        for(size_t e=0;e<bytes.size();e++)wErr=std::max(wErr,std::abs(bytes[e]-bytesUsed[e])/std::max(1.,bytes[e]));
        check(std::max({aErr,tErr,wErr})<1.e-7,"work ledger mismatch");
        std::sort(st.samples.begin(),st.samples.end());
        std::ofstream o(prefix+".json");check(o.good(),"output");o<<std::setprecision(16);
        o<<"{\"mode\":\""<<mode<<"\",\"seed\":"<<w.seed<<",\"nodes\":"<<n<<",\"hours\":"<<end/3600
         <<",\"N\":"<<st.created<<",\"complete\":"<<st.done<<",\"ms\":"<<1000*st.total/st.done
         <<",\"area\":"<<st.total<<",\"up\":"<<st.source<<",\"wire\":"<<st.wire<<",\"compute\":"<<st.cpu
         <<",\"io\":"<<ioArea<<",\"ioMB\":"<<ioMB<<",\"cpu_balance\":"<<cpuError
         <<",\"evicted\":"<<evicted<<",\"memwait_in_compute\":"<<memwait<<",\"peak_wait\":"<<waitingPeak
         <<",\"pre_MB\":"<<preMB<<",\"pre_install\":"<<preInstall
         <<",\"admission\":"<<blockedArea<<",\"delayed\":"<<delayed<<",\"peak_credit_MB\":"<<peakCredit
         <<",\"commits\":"<<commits<<",\"tile_reads\":"<<tileReads
         <<",\"boot\":"<<st.boot<<",\"p95\":"<<st.pct(.95)<<",\"p99\":"<<st.pct(.99)
         <<",\"p999\":"<<st.pct(.999)<<",\"max\":"<<st.longest<<",\"over1s\":"<<st.over
         <<",\"max_active\":"<<st.peak<<",\"max_boundary\":"<<st.peakFrame<<",\"drain\":"<<now-end
         <<",\"stage_calls\":"<<st.jobs<<",\"transfers\":"<<st.flows<<",\"logical_MB\":"<<st.wireBytes
         <<",\"intermediate_MB\":"<<st.between<<",\"install\":"<<st.installs<<",\"cache\":"<<st.hit
         <<",\"download_MB\":"<<st.bootBytes<<",\"peak_ram_ratio\":"<<st.peakMem<<",\"peak_disk_ratio\":"<<st.peakDisk
         <<",\"src_hash\":"<<st.inputs<<",\"up_hash\":"<<st.uploaded<<",\"schedule_hash\":"<<st.assigned
         <<",\"gap\":"<<st.peakGap<<",\"area_err\":"<<aErr<<",\"time_err\":"<<tErr<<",\"work_err\":"<<wErr
         <<",\"wall\":"<<secs<<",\"commission\":"<<prep<<",\"counts\":";arr(o,st.counts);
        o<<",\"business_area\":";arr(o,st.cost);o<<",\"cpu_work\":";arr(o,calc);
        o<<",\"cpu_supply\":";arr(o,calcSupply);o<<",\"net_work\":";arr(o,bytes);
        o<<",\"net_supply\":";arr(o,bytesSupply);o<<"}\n";
    }
    void execute(bool commissioned){
        auto start=std::chrono::steady_clock::now();boundary();double prep=0;
        if(commissioned){
            while(!net.empty()){now=netEnd;finishNet();}
            prep=now;now=netTime=0;
            preMB=st.bootBytes;preInstall=st.installs;
            st.bootBytes=0;st.installs=0;st.pulls=0;
            for(auto& row:ins)for(auto& a:row)a.lru=0;
            std::fill(bytes.begin(),bytes.end(),0);std::fill(bytesUsed.begin(),bytesUsed.end(),0);
            std::fill(busy.begin(),busy.end(),0);
        }
        while(true){
            double t=frame<=w.frames?frame*step:INFINITY;int ev=0,idx=0;
            if(arrive<t){t=arrive;ev=1;}
            if(netEnd<t){t=netEnd;ev=2;}
            if(!alarms.empty()&&alarms.top().at<t){t=alarms.top().at;ev=3;}
            for(int j=0;j<n;j++)if(host[j].finish<t){t=host[j].finish;ev=4;idx=j;}
            if(!std::isfinite(t))break;
            check(t>=now,"negative time");st.area+=(t-now)*occupancy;now=t;
            if(ev==0)boundary();else if(ev==1)generate();else if(ev==2)finishNet();
            else if(ev==3)signal();else finishCPU(idx);
            if(!wake.empty())release();
        }
        result(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),prep);
    }
};
}
int main(int argc,char** argv){
    try{
        if(argc!=5)throw std::runtime_error("world mode output warm|cold");
        std::ifstream s(argv[1]);World w(s);
        Engine e(w,argv[2],argv[3]);e.execute(std::string(argv[4])=="warm");
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
    return 0;
}
