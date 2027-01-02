#include "resource228.hpp"
#include <random>
#include <queue>
#include <deque>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <memory>
#include <limits>

// Only the part of projected CPU pressure that can overlap a transfer is
// discounted. Increasing the transfer duration must never lower path cost.
API double transfer228(double d,double waiting,double alpha,int shadow){
    return d-min((shadow?.65:1.)*alpha*waiting,.7*d);
}
namespace edge228 {
// Keep the low part of a sum even on platforms where long double is binary64.
struct Time {
    double hi,lo;
    Time(double t=0):hi(t),lo(0){}
    explicit operator double() const{return hi+lo;}
    bool operator<(Time b)const{return hi<b.hi||(hi==b.hi&&lo<b.lo);}
    bool operator>(Time b)const{return b<*this;}
    bool operator>=(Time b)const{return !(*this<b);}
    bool operator==(Time b)const{return hi==b.hi&&lo==b.lo;}
    double operator-(Time b)const{return (hi-b.hi)+(lo-b.lo);}
    Time operator+(double dt)const{
        double a=hi+dt,v=a-hi;
        double b=((hi-(a-v))+(dt-v))+lo;
        Time t(a+b);t.lo=b-(t.hi-a);return t;
    }
};
constexpr double INF=1e90;
using U64=uint64_t;
struct Random {
    mt19937_64 gen;
    normal_distribution<double> normal;
    explicit Random(U64 seed):gen(seed){}
    double u(){return (double(gen()>>12)+.5)*0x1p-52;}
    double expTime(double mean){return -mean*log(u());}
    int index(int n){return int(u()*n);}
};
struct Request {
    U64 id;
    int user,ap,s,i,j,origin,step;
    Time birth,up,start,last,end;
    double w[5],data[5],rem,rate,peak,cpu,ing,inter,cshare,ishare,xshare;
    int sign[5],dest[5],type; double est[5],pred[5];
    const List* path;
    bool received;
};
using R=Request*;
using Active=vector<R>;
struct Sooner{bool operator()(R a,R b)const{return a->up!=b->up?a->up>b->up:a->id>b->id;}};
struct User {int g,ap,group,sub[4];double radio,accept,prob[4],types[4][6];};
struct Event {Time t;int id;bool operator<(const Event&b)const{return t>b.t;}};
struct Signal{double v,mean;};
struct Node {
    int g,sg; double rated,F,ram,disk;
    Active run;
    Time next=INF;
    R first=nullptr;
};
struct Link {int g,h,sg;double rated,C;Active run;};
struct Stage {double frac,width,ram,disk;};
struct Tape {
    uint64_t id;
    double birth,delay,upload,ingress,compute,inter,work,bytes,logical,cross,hop;
    uint32_t user,svc,route,mask;
};
static_assert(sizeof(Tape)==112);
using Callback=int(*)(double,int,double*,double*,double*);
using Schedule=int(*)(double,int,int,int,double*,double*,double*,double*);
struct Engine {
    int n,s,k,m,g,a,l,mode,rule;
    double lambda,active,stop,period;
    List off,base;
    Vec work,slow;
    double multiplier(R q,int i,int j)const{return slow[(i*6+q->type)*n+j];}
    vector<User> users;
    vector<Node> nodes;
    vector<Link> edges;
    vector<Stage> st;
    vector<List> paths,allowed;
    Vec x,pinned,share,starts,obs,stageObs;
    vector<Signal> sig;
    int individual,geo,point,content,pulse,intensity,mix,bins,ext; Vec blocks0,dens,profile,logits,recent;
    priority_queue<Event> updates,arr;
    priority_queue<R,Active,Sooner> upload;
    Random clock,marks,external,policy;
    deque<Request> pool;
    Active available,wire;
    Time now=0,nextWire=INF;
    R firstWire=nullptr;
    double *stats,*detail,*history,*service;
    int step=0;
    U64 hash=0;
    Callback change;
    Schedule choose;
    FILE* fp;
    Engine(const double *d,U64 seed,int whole,int sel,double T,double interval,double *out,
           double *parts,double *hist,double *bySvc,Callback cb,Schedule sc,FILE *file):
        mode(whole),rule(sel),stop(T),period(interval),clock(seed),marks(seed^0x91572),
        external(seed^0x452343),policy(seed^0x196746),stats(out),detail(parts),history(hist),
        service(bySvc),change(cb),choose(sc),fp(file) {
        auto get=[&](){return *d++;};
        n=get();s=get();k=get();m=get();g=get();a=get();l=get();lambda=get();
        need(n>=1&&n<=50&&s>=1&&s<=20&&k<=100&&g>0&&m>0&&stop>0&&period>0,"dimensions");
        for(int i=0;i<=s;i++)off.push_back(get());
        for(int i=0;i<s;i++){base.push_back(get());work.push_back(get());}
        st.resize(k);for(auto &v:st)v={get(),get(),get(),get()};
        nodes.resize(n);
        for(auto &v:nodes){v.g=get();v.rated=get();v.ram=get();v.disk=get();}
        edges.resize(l);
        for(auto &v:edges){v.g=get();v.h=get();v.rated=get();}
        paths.resize((n+a)*n);
        for(auto &path:paths){
            int len=get();while(len--){int e=get();need(e>=0&&e<l,"path");path.push_back(e);}
        }
        users.resize(m);
        for(auto &u:users){
            u.g=get(); u.ap=get(); u.radio=get(); u.group=get(); u.accept=get();
            for(int h=0;h<4;h++){
                u.sub[h]=get(); u.prob[h]=get();
                for(int b=0;b<6;b++)u.types[h][b]=get();
            }
        }
        blocks0.assign(d,d+g*s); d+=g*s;
        dens.assign(d,d+6*s); d+=6*s;
        profile.assign(d,d+18*k); d+=18*k;
        slow.assign(d,d+6*k*n);d+=6*k*n;
        int ng=get();
        logits.assign(d,d+6*s*ng); d+=6*s*ng;
        x.assign(d,d+k*n); d+=k*n;
        share.assign(d,d+s*n);d+=s*n;
        pinned.resize(k*n);allowed.resize(k);starts.resize(k);
        obs.resize(3*n+2*l); stageObs.resize(2*g*k+s);
        // The exogenous generators have no access to the deployment.
        individual=signals(m,480); point=signals(a,1080);
        auto variable=[&](int count){
            int i=sig.size();
            while(count--)signals(1,get());
            return i;
        };
        geo=variable(g*s); content=variable(6*a*s);
        pulse=variable(g+ng); intensity=variable(g+ng); mix=variable(ng*s);
        bins=60;
        recent.resize(bins*(g+ng)+a*s*6);
        ext=signals(g,1800);
        for(auto &v:nodes)v.sg=signals(1,720);
        for(auto &v:edges)v.sg=signals(1,480);
        for(int j=0;j<n;j++)nodes[j].F=power(j);
        for(int e=0;e<l;e++)edges[e].C=band(e);
        renew(0);
    }
    int signals(int count,double mean){
        int first=sig.size();
        for(int i=0;i<count;i++){
            updates.push({external.expTime(mean),int(sig.size())});
            sig.push_back({2*external.u()-1,mean});
        }
        return first;
    }
    double y(int i)const{return sig[i].v;}
    double power(int j){
        auto &v=nodes[j];return v.rated*(.90-.04*y(ext+v.g)+.06*y(v.sg));
    }
    double band(int e){
        auto &b=edges[e];return .94*b.rated*(.93-.02*(y(ext+b.g)+y(ext+b.h))+.03*y(b.sg));
    }
    double activity(int i)const{
        double z=(1+y(pulse+i))*.5;
        return 1+(.30+.20*y(intensity+i))*(3*z*z-1);
    }
    static constexpr double ceiling=1.1*1.12*1.3*1.3*2.;
    void renew(Time t){
        // Homogeneous dominating process, marked before thinning; never a time grid.
        Time next=t+clock.expTime(1/(m*.014*ceiling));
        if(next<stop)arr.push({next,clock.index(m)});
    }
    void arrive(){
        int u=arr.top().id;arr.pop();renew(now);
        const auto &v=users[u];
        double z=clock.u(); int h=0;
        while(h<3&&z>=v.prob[h])h++;
        z=clock.u();int type=0;
        while(type<5&&z>=v.types[h][type])type++;
        int b=v.sub[h],gs=v.group*s+b,ask=(v.ap*s+b)*6+type;
        double omega=1./(1+exp(-logits[gs*6+type]-.9*y(mix+gs)));
        double arrival=v.accept*(1+.10*y(individual+u))*(1+.12*y(point+v.ap))*
            (1+.30*y(geo+v.g*s+b))*(1+.30*y(content+ask))*
            (omega*activity(v.g)+(1-omega)*activity(g+v.group));
        if(clock.u()*ceiling>arrival)return;
        int mean=blocks0[v.g*s+b], r=mean/8;
        int blocks=mean-2*r+marks.index(2*r+1)+marks.index(2*r+1);
        double data=768.*blocks*8e-9;
        double speed=250+475*erfc(-(v.radio+sqrt(.4475)*marks.normal(marks.gen))/sqrt(2.));
        if(available.empty()){pool.emplace_back();available.push_back(&pool.back());}
        R q=available.back();available.pop_back();
        *q=Request{};
        q->id=++stats[0];q->s=b;q->user=u;q->ap=v.ap;q->birth=now;q->up=now+1000*data/speed;
        q->i=off[b];q->j=-1;q->step=step;q->data[0]=q->pred[0]=data;q->type=type;
        double total=0;
        int bin=min(bins-1,max(0,int((double(now)-step*period)*bins/period)));
        recent[v.g*bins+bin]++;recent[(g+v.group)*bins+bin]++;
        recent[recent.size()-a*s*6+ask]++;
        stageObs[2*g*k+b]++;
        for(int i=off[b],d=0;i<off[b+1];i++,d++){
            int sign=marks.u()<.5?1:-1;
            const double *pp=profile.data()+(i*6+type)*3;
            q->sign[d]=sign;
            q->est[d]=dens[b*6+type]*blocks*pp[0];
            q->w[d]=q->est[d]*(1.+sign*.20);
            total+=q->w[d];
            stageObs[v.g*k+i]++;
            stageObs[g*k+v.g*k+i]+=q->est[d];
            if(i+1<off[b+1]){
                q->data[d+1]=nearbyint(blocks*pp[1]*(1+sign*.10))*pp[2]*8e-9;
                q->pred[d+1]=blocks*pp[1]*pp[2]*8e-9;
            }
            hash=(hash^U64(sign+2))*1099511628211ULL;
        }
        hash=(hash^U64(u*128+6*b+type)^U64(double(q->up)*1e8)^U64(blocks))*1099511628211ULL;
        stats[10]+=total;stats[11]+=data;
        if(now<stop-60)stats[39]+=total;
        upload.push(q);
    }
    void state(){
        for(int j=0;j<n;j++){
            auto &v=nodes[j];obs[3*j]=v.F;obs[3*j+1]=v.run.size();obs[3*j+2]=0;
            for(R r:v.run)obs[3*j+2]+=max(0.,r->rem-double(now-r->last)*r->rate);
        }
        for(int e=0;e<l;e++){
            obs[3*n+2*e]=edges[e].C;obs[3*n+2*e+1]=edges[e].run.size();
        }
        obs.resize(3*n+2*l);
        auto pos=obs.size();obs.push_back(0.);
        auto expose=[&](R q,int transferring){
            obs[pos]++;
            obs.insert(obs.end(),{double(q->id),double(q->user),double(q->s),double(q->i),
                        double(q->origin),double(q->j),double(transferring),double(now-q->birth),
                        max(0.,q->rem-double(now-q->last)*q->rate),q->rate});
            obs.insert(obs.end(),q->est,q->est+5);
            obs.insert(obs.end(),q->pred,q->pred+5);
        };
        for(auto &v:nodes)for(R q:v.run)expose(q,0);
        for(R q:wire)expose(q,1);
    }
    void deploy(bool initial=false){
        bool changed=false;
        if(!initial&&change){
            Vec old=x;
            state();
            Vec all=obs;
            all.insert(all.end(),stageObs.begin(),stageObs.end());
            all.insert(all.end(),recent.begin(),recent.end());
            int act=change(double(now),step,x.data(),pinned.data(),all.data());
            need(act>=0,"D/T callback");
            if(!act)x=old;
            changed=old!=x;
            stats[24]+=act;stats[25]+=changed;
        }
        for(auto &v:allowed)v.clear();
        int b=0;
        for(int j=0;j<n;j++){
            double ram=0,disk=0; b=0;
            for(int i=0;i<k;i++){
                if(i==off[b+1])b++;
                int idx=i*n+j;
                need(x[idx]==0||x[idx]==1,"nonbinary D");
                need(pinned[idx]>=0,"negative reference");
                if(mode)need(x[idx]==x[off[b]*n+j],"partial O");
                if(x[idx])allowed[i].push_back(j);
                if(x[idx]||pinned[idx]){
                    ram+=st[i].ram;disk+=st[i].disk;
                }
            }
            need(ram<=nodes[j].ram&&disk<=nodes[j].disk,"asset overflow");
        }
        for(auto &v:allowed)need(!v.empty(),"uncovered stage");
        fill(recent.begin(),recent.end(),0.);
        fill(stageObs.begin(),stageObs.end(),0);
    }
    void pin(R q,int delta){
        if(!mode)pinned[q->i*n+q->j]+=delta;
        else for(int i=off[q->s];i<off[q->s+1];i++)pinned[i*n+q->j]+=delta;
    }
    void advance(R q,bool cpu){
        double dt=double(now-q->last),give=q->rate*dt;
        if(q->end==now){
            stats[29]=max(stats[29],abs(give-q->rem)/(1e-12+1e-10*q->rem));
            give=q->rem;
        }
        need(give<=q->rem+1.e-12+q->rem*1e-10,"progress");
        if(cpu){
            q->cshare+=dt*(1-q->rate/q->peak);stats[12]+=give;
            detail[q->j]+=give;
        }else{
            (q->origin>=n?q->ishare:q->xshare)+=dt*(1-q->rate/q->peak);
            stats[13]+=give;
            for(int e:*q->path)detail[2*n+e]+=give;
        }
        q->rem-=give;q->last=now;
    }
    void cpu(int j){
        auto &v=nodes[j];v.next=INF;v.first=nullptr;
        if(v.run.empty())return;
        double total=0;
        for(R q:v.run){
            advance(q,true);
            need(q->rem>0,"simultaneous CPU finish");
            q->rate=sqrt(q->rem);total+=q->rate;
        }
        double sum=0;
        for(R q:v.run){
            q->peak=v.F;q->rate*=v.F/total;
            q->end=now+q->rem/q->rate;
            sum+=q->rate;
            if(q->end<v.next){v.next=q->end;v.first=q;}
        }
        stats[19]=max(stats[19],abs(sum/v.F-1));
        stats[16]++;
    }
    static void erase(Active &v,R q){
        auto it=find(v.begin(),v.end(),q);need(it!=v.end(),"missing activity");*it=v.back();v.pop_back();
    }
    void cpuStart(R q){
        int h=q->i-off[q->s];
        q->start=q->last=now;q->rem=q->w[h]*multiplier(q,q->i,q->j);stats[10]+=q->rem-q->w[h];q->rate=0;q->peak=1;q->end=INF;
        nodes[q->j].run.push_back(q);cpu(q->j);stats[14]++;
    }
    Active affected;
    List touched;
    void collect(R root){
        if(find(affected.begin(),affected.end(),root)!=affected.end())return;
        auto start=affected.size();affected.push_back(root);
        for(auto i=start;i<affected.size();i++)for(int e:*affected[i]->path){
            if(find(touched.begin(),touched.end(),e)!=touched.end())continue;
            touched.push_back(e);
            for(R q:edges[e].run)if(find(affected.begin(),affected.end(),q)==affected.end())affected.push_back(q);
        }
    }
    void refresh(){
        if(!affected.empty()){
            stats[17]++;
            for(R q:affected){
                advance(q,false);
                need(q->rem>0,"wire residual");
                q->peak=INF;
                for(int e:*q->path)q->peak=min(q->peak,edges[e].C);
                q->rate=q->peak;
            }
            bool bottleneck=false;
            if(affected.size()>1)for(int e:touched){
                double sum=0;
                for(R q:edges[e].run)sum+=q->rate;
                if(sum>edges[e].C)bottleneck=true;
            }
            if(bottleneck){
                Vec w,c,rates;vector<List> adj;
                for(auto q:affected)w.push_back(q->rem);
                for(int e:touched)if(!edges[e].run.empty()){
                    c.push_back(edges[e].C);adj.emplace_back();
                    for(auto q:edges[e].run)
                        adj.back().push_back(find(affected.begin(),affected.end(),q)-affected.begin());
                }
                double gap;
                stats[18]+=allocate(w,adj,c,rates,gap);
                stats[20]=max(stats[20],gap);
                for(size_t i=0;i<affected.size();i++)affected[i]->rate=rates[i];
                for(int e:touched){
                    double sum=0;
                    for(auto q:edges[e].run)sum+=q->rate;
                    stats[21]=max(stats[21],sum/edges[e].C-1);
                }
            }
            for(R q:affected)q->end=now+q->rem/q->rate;
        }
        affected.clear();touched.clear();
        firstWire=nullptr;nextWire=INF;
        for(auto q:wire)if(q->end<nextWire){nextWire=q->end;firstWire=q;}
    }
    void wireStart(R q){
        auto &path=paths[q->origin*n+q->j];
        q->start=q->last=now;q->end=INF;q->peak=1;q->rate=0;
        q->path=&path;
        q->rem=q->data[q->i-off[q->s]];
        stats[15]++;stats[22]+=q->rem*path.size();
        if(q->origin<n){stats[23]+=q->rem;stats[33]++;}
        wire.push_back(q);for(int e:path)edges[e].run.push_back(q);
        collect(q);refresh();
    }
    double linkCost(int u,int j,double d,double crowd)const{
        if(u==j)return 0;
        double secs=0;
        for(int e:paths[u*n+j])secs=max(secs,(1+crowd*edges[e].run.size())/edges[e].C);
        return d*secs;
    }
    // Dynamic program over every legal suffix. Its recommendation expires at the
    // next stage. Prices use only the current snapshot, never a later arrival.
    int suffix(R q){
        int lo=off[q->s],end=off[q->s+1];
        double load[50]={},cnt[50]={};
        for(int j=0;j<n;j++){
            for(R b:nodes[j].run){
                double rem=max(0.,b->rem-double(now-b->last)*b->rate);
                load[j]+=rem;
                for(int z=b->i+1;z<off[b->s+1]&&(mode||x[z*n+j]);z++)
                    load[j]+=(mode?1.:.65)*b->est[z-off[b->s]]*multiplier(b,z,j);
                cnt[j]++;
            }
        }
        for(auto b:wire){
            load[b->j]+=b->est[b->i-off[b->s]]*multiplier(b,b->i,b->j);
            for(int z=b->i+1;z<off[b->s+1]&&(mode||x[z*n+b->j]);z++)
                load[b->j]+=(mode?1.:.65)*b->est[z-off[b->s]]*multiplier(b,z,b->j);
            cnt[b->j]++;
        }
        double alpha=rule==6?1.:rule==7?.6:rule==8?1.35:rule==9?2.:rule==10?3.:1.55;
        double tail[2][50];
        for(int z=end-1;z>=q->i;--z){
            int h=z-lo;
            for(int j:allowed[z]){
                double F=nodes[j].F;
                double estimate=q->est[h]*multiplier(q,z,j);
                double c=estimate/F;
                double extra=alpha*min(load[j]/F,sqrt(max(0.,load[j]*cnt[j]*estimate))/F);
                if(z==q->i)extra=alpha*load[j]/F;
                if(rule==11){
                    // Insert price from current competing work; no future arrival or hidden mark.
                    double shadow=2*sqrt(load[j]*max(1.,cnt[j])*estimate)/F;
                    extra=.65*extra+.35*shadow;
                }
                double value=0;
                if(z+1<end){
                    value=INF;
                    for(int b:allowed[z+1]){
                        if(mode&&b!=j)continue;
                        double t=linkCost(j,b,q->pred[h+1],.7)+tail[1-(z&1)][b];
                        value=min(value,t);
                    }
                }
                tail[z&1][j]=c+value+((z==q->i)?extra:(mode?0.:.20*extra));
            }
        }
        double best=INF;int choice=-1;
        for(int j:allowed[q->i]){
            double d=linkCost(q->origin,j,q->pred[q->i-lo],.7);
            double t=tail[q->i&1][j]+transfer228(d,load[j]/nodes[j].F,alpha,rule==11);
            if(t<best){best=t;choice=j;}
        }
        return choice;
    }
    int pick(R q){
        int i=q->i,h=i-off[q->s],end=off[q->s+1],u=q->origin;
        const auto &cand=allowed[i];
        if(choose){
            state();double attrs[14]={double(q->s),double(q->user),double(q->id)};attrs[13]=q->type;
            copy_n(q->est,5,attrs+3);copy_n(q->pred,5,attrs+8);
            int j=choose(double(now),i,u,mode,attrs,x.data(),pinned.data(),obs.data());
            need(j>=0&&j<n&&x[i*n+j],"S illegal");return j;
        }
        if(cand.size()==1)return cand[0];
        if(rule>=6)return suffix(q);
        if(rule==0){
            double z=policy.u();
            for(int j:cand)if((z-=share[q->s*n+j])<=0)return j;
            return cand.back();
        }
        double all=accumulate(q->est+h,q->est+h+end-i,0.);
        double best=INF;int ans=-1;
        for(int j:cand){
            auto &v=nodes[j];
            double d=linkCost(u,j,q->pred[h],rule==1?0:rule==3?.85:.55);
            double workHere=q->est[h];
            if(mode||rule==1)workHere=all;
            else if(rule!=3){
                for(int z=i+1;z<end&&x[z*n+j];z++)workHere+=q->est[h+z-i];
            }
            double queue=0,sq=0;
            if(rule>1)for(R a:v.run){
                double rem=max(0.,a->rem-double(now-a->last)*a->rate);
                int length=off[a->s+1]-a->i;
                if(mode)rem+=accumulate(a->est+a->i-off[a->s]+1,a->est+a->i-off[a->s]+length,0.);
                queue+=rem;sq+=sqrt(rem*q->est[h]);
            }
            double pressure=0;
            if(rule>1)for(R a:edges[paths[n*n+j].back()].run)
                pressure+=a->est[a->i-off[a->s]];
            double extra=max(0.,queue-d*v.F);
            double loss=rule==2?extra:rule==3?sq:rule==4?.55*extra+.45*sq+.55*pressure:extra+.9*pressure;
            double value=d+(workHere+loss)/v.F;
            if(!mode&&workHere<all){
                int z=i+1;
                if(rule!=3)while(z<end&&x[z*n+j])z++;
                if(z<end){
                    double f=INF,wt=q->est[h+z-i];
                    for(int b:allowed[z])f=min(f,linkCost(j,b,q->pred[h+z-i],.3)+wt*(1+.35*nodes[b].run.size())/nodes[b].F);
                    value+=f+max(0.,all-workHere-wt)/135;
                }
            }
            if(value<best){best=value;ans=j;}
        }
        return ans;
    }
    void schedule(R q){
        int h=q->i-off[q->s];
        q->origin=h?q->j:n+q->ap;
        // Arrival at a stage discloses its real input only.
        q->pred[h]=q->data[h];
        if(!mode||h==0){
            q->j=pick(q);pin(q,1);stats[26]++;
        }
        q->dest[h]=q->j;
        if(q->origin==q->j)cpuStart(q);else wireStart(q);
    }
    void finish(R q){
        stats[1]++;
        double t=double(now-q->birth),up=double(q->up-q->birth);
        stats[2]+=t;stats[3]+=up;stats[4]+=q->ing;stats[5]+=q->cpu;stats[6]+=q->inter;
        stats[7]+=q->cshare;stats[8]+=q->ishare;stats[9]+=q->xshare;
        stats[27]=max(stats[27],abs(t-up-q->ing-q->cpu-q->inter));
        stats[31]=max(stats[31],t);
        double total=0,logic=0,cross=0,hop=0;unsigned route=0,mask=0;
        int len=off[q->s+1]-off[q->s];
        for(int h=0;h<len;h++){
            total+=q->w[h];route|=unsigned(q->dest[h])<<(6*h);mask|=(q->sign[h]>0)<<h;
            if(h){logic+=q->data[h];if(q->dest[h]!=q->dest[h-1])cross+=q->data[h];}
            hop+=q->data[h]*paths[(h?q->dest[h-1]:n+q->ap)*n+q->dest[h]].size();
        }
        stats[32]+=logic;
        double *p=service+q->s*10;
        p[0]++;p[1]+=t;p[2]+=q->cpu;p[3]+=q->ing;p[4]+=q->inter;p[5]+=logic;p[6]+=cross;
        p[7]+=total;p[8]+=q->cshare;p[9]+=up;
        if(fp){
            Tape row{q->id,double(q->birth),t,up,q->ing,q->cpu,q->inter,total,q->data[0],
                     logic,cross,hop,unsigned(q->user),unsigned(q->s),route,mask|(unsigned(q->type)<<8)};
            need(fwrite(&row,sizeof(row),1,fp)==1,"raw output");
        }
        available.push_back(q);
    }
    void excess(int j){
        double dt=max(0.,min(now,Time(stop))-startsNode[j]);
        for(int t=60;t<=192;t++)stats[40+t-60]+=dt*max(0.,nodes[j].F-t);
    }
    void perturb(){
        auto ev=updates.top();updates.pop();int v=ev.id;
        sig[v].v=2*external.u()-1;
        updates.push({now+external.expTime(sig[v].mean),v});
        if(v<ext)return;
        int regionId=v<ext+g?v-ext:-1;
        for(int j=0;j<n;j++)if(nodes[j].sg==v||nodes[j].g==regionId){
            excess(j);
            auto &z=nodes[j];detail[n+j]+=double(now-startsNode[j])*z.F;startsNode[j]=now;
            z.F=power(j);cpu(j);
        }
        for(int e=0;e<l;e++){
            auto &z=edges[e];
            if(z.sg!=v&&z.g!=regionId&&z.h!=regionId)continue;
            detail[2*n+l+e]+=double(now-startsEdge[e])*z.C;startsEdge[e]=now;
            z.C=band(e);for(R q:z.run)collect(q);
        }
        if(!affected.empty())refresh();
    }
    vector<Time> startsNode,startsEdge;
    void run(){
        deploy(true);
        startsNode.resize(n);startsEdge.resize(l);
        Time boundary=min(period,stop);
        long double area=0,previous=0;
        Active ready;
        vector<int> dirty;
        while(now<stop||stats[0]>stats[1]){
            Time next=min({boundary,nextWire,updates.top().t,upload.empty()?Time(INF):upload.top()->up,
                           arr.empty()?Time(INF):arr.top().t});
            int j0=-1;
            for(int j=0;j<n;j++)if(nodes[j].next<next){next=nodes[j].next;j0=j;}
            need(next>=now&&next<INF,"event order");
            area+=(next-now)*(stats[0]-stats[1]);
            now=next;stats[30]++;
            if(j0>=0||nextWire==now||boundary==now||updates.top().t==now){
                if(nextWire==now){
                    for(R q:wire)if(q->end==now){collect(q);ready.push_back(q);}
                    for(R q:ready){
                        advance(q,false);
                        (q->origin>=n?q->ing:q->inter)+=double(now-q->start);
                        erase(wire,q);erase(affected,q);
                        for(int e:*q->path)erase(edges[e].run,q);
                        q->path=nullptr;q->received=true;
                    }
                    refresh();
                }
                for(int j=0;j<n;j++)if(nodes[j].next==now){
                    auto &v=nodes[j];dirty.push_back(j);
                    for(size_t h=0;h<v.run.size();){
                        R q=v.run[h];
                        if(q->end!=now){h++;continue;}
                        v.run[h]=v.run.back();v.run.pop_back();advance(q,true);
                        q->cpu+=double(now-q->start);
                        bool done=q->i+1==off[q->s+1];
                        if(!mode||done)pin(q,-1);
                        q->i++;
                        if(done)finish(q);else ready.push_back(q);
                    }
                }
                for(int j:dirty)cpu(j);
                dirty.clear();
            }
            while(updates.top().t==now)perturb();
            if(boundary==now){
                auto rec=history+step*7;
                rec[0]=double(now);rec[1]=stats[0];rec[2]=stats[1];rec[3]=double(area-previous);
                rec[4]=accumulate(pinned.begin(),pinned.end(),0.);
                for(auto &v:nodes)for(auto q:v.run)rec[5]+=q->rem-double(now-q->last)*q->rate;
                for(auto q:wire)rec[6]+=q->rem-double(now-q->last)*q->rate;
                previous=area;
                if(now<stop){
                    ++step;deploy();boundary=min(stop,(step+1)*period);
                }else boundary=INF;
            }
            while(!arr.empty()&&arr.top().t==now)arrive();
            while(!upload.empty()&&upload.top()->up==now){ready.push_back(upload.top());upload.pop();}
            if(ready.size()>1)sort(ready.begin(),ready.end(),[](R a,R b){return a->id<b->id;});
            for(R q:ready){
                if(q->received){
                    q->received=false;
                    // Wire arrivals start computation without invoking S twice.
                    cpuStart(q);
                }else schedule(q);
            }
            ready.clear();
            stats[34]=max(stats[34],stats[0]-stats[1]);
        }
        need(accumulate(pinned.begin(),pinned.end(),0.)==0,"unreleased replica");
        stats[28]=double(now);stats[35]=double(area);stats[36]=double(area-previous);
        stats[37]=unsigned(hash);stats[38]=unsigned(hash>>32);
        for(int j=0;j<n;j++){excess(j);detail[n+j]+=double(now-startsNode[j])*nodes[j].F;}
        for(int e=0;e<l;e++)detail[2*n+l+e]+=double(now-startsEdge[e])*edges[e].C;
    }
};
}
API int run228(const double *data,uint64_t seed,int whole,int sel,double stop,double period,
               double *out,double *usage,double *history,double *service,edge228::Callback cb,
               edge228::Schedule sc,const char* file,char* err){
    FILE* f=nullptr;
    try{
        if(file&&*file){f=fopen(file,"wbx");need(f,"raw open");}
        edge228::Engine eng(data,seed,whole,sel,stop,period,out,usage,history,service,cb,sc,f);
        eng.run();
        if(f){int status=fclose(f);f=nullptr;need(status==0,"raw flush");}
        return 0;
    }catch(const exception &ex){
        if(f)fclose(f);snprintf(err,255,"%s",ex.what());return -1;
    }
}
