#pragma once
#include "types.hpp"
#include <fstream>
#include <random>
#include <numeric>
#include <queue>
#include <iomanip>
#include <iostream>
#include <functional>
#include <chrono>
#include <deque>

namespace e197 {
constexpr double Mi=1.048576, step=300., opportunity=7200.;
inline void check(bool a,const char *msg){ if(!a) throw std::runtime_error(msg); }
inline Real values(std::istream &s,int m) {
    Real a(m); for(double& x:a){ s>>x;check(s.good()&&std::isfinite(x)&&x>=0,"bad physical input"); }return a;
}
struct World {
    View v;
    int n, frames;
    uint64_t seed;
    Real base, speed;
    double archive, tile;
    Rows history;
    std::vector<Rows> actual;
    Rows avail;
    Real nic;
    int originIO;
    std::vector<int> writeIO,readIO;
    explicit World(std::istream &s) {
        s>>seed>>n>>frames;
        check(n>=8&&n<=128&&frames>=1,"size");
        v.n=n;
        v.mem=values(s,I);v.disk=values(s,I);v.image=values(s,I);
        v.par=values(s,I);v.out=values(s,I);v.in=values(s,B);
        v.scratch=values(s,I);
        v.ram=values(s,n);v.ssd=values(s,n);base=values(s,n);
        speed=values(s,n);nic=values(s,n);
        v.cpu.assign(I,Real(n));
        for(int i=0;i<I;i++)v.cpu[i]=values(s,n);
        v.prev=v.cache=Mat(I,std::vector<int>(n));
        v.lat.assign(n,Real(n));v.path.resize(n,Mat(n));
        int edges;s>>edges;
        v.link=values(s,edges);
        for(int j=0;j<n;j++) for(int k=0;k<n;k++) {
            int len;s>>v.lat[j][k]>>len;
            check(len>=0&&len<=n+3&&(len>0)==(j!=k),"path");
            for(int l=0;l<len;l++){int e;s>>e;check(e>=0&&e<edges,"edge");v.path[j][k].push_back(e);}
        }
        originIO=v.link.size();v.link.push_back(2000.);
        for(int j=0;j<n;j++){
            writeIO.push_back(v.link.size());v.link.push_back(1200.);
            readIO.push_back(v.link.size());v.link.push_back(2000.);
        }
        // A new system has only its own pre-observation record, never a prior run's jobs.
        for(int f=0;f<24;f++)history.push_back(values(s,n*B));
        for(int f=0;f<frames;f++){
            avail.push_back(values(s,n));Rows r;
            for(int b=0;b<B;b++)r.push_back(values(s,n));
            actual.push_back(r);
        }
        s>>archive>>tile;check(s.good()&&archive>0&&tile>0,"missing I/O sizes");
    }
    void observe(){
        v.demand.assign(B,Real(n));
        for(auto &df:history) for(int b=0;b<B;b++) for(int j=0;j<n;j++)
            v.demand[b][j]+=df[b*n+j]/(history.size()*step);
    }
};
inline void hashadd(uint64_t &h,uint64_t a){h=(h^a)*1099511628211ULL;}
struct Stats {
    long long created=0,done=0, jobs=0,flows=0,over=0,hit=0,pulls=0,installs=0,chosen=0;
    uint64_t inputs=1469598103934665603ULL, uploaded=inputs, assigned=inputs;
    long double source=0,cpu=0,wire=0,boot=0,total=0,area=0,lower=0;
    double longest=0,peakGap=0, peakMem=0,peakDisk=0, bootBytes=0, wireBytes=0, between=0;
    double wt=0.,nat=0.;
    int peak=0,peakFrame=0;
    std::array<long long,B> counts{},served{};
    std::array<long double,B> cost{};
    Real samples;
    double pct(double p)const {return samples.at(size_t(std::ceil(samples.size()*p))-1);}
};
struct Job {
    int b,entry,i,j;
    uint64_t id;
    double time,upload,scale,since,base;
    bool read=false;
    int reserved_at=-1;
    double reserved_mb=0;
};
struct Instance {
    bool resident=false,loading=false,ready=false,wanted=false,cached=false;
    int pins=0;
    double lru=0;
    std::vector<Job*> queue;
};
struct CPU {
    std::vector<Job*> q;
    Real w,rate;
    double t=0, finish=INFINITY, backlog=0;
    int next=-1;
    void tick(double now,double& spent) {
        double dt=now-t; t=now;
        for(size_t a=0;a<q.size();a++){
            double u=std::min(w[a],dt*rate[a]); spent+=u;w[a]-=u;backlog-=u;
        }
        if(backlog<0)backlog=0;
    }
    // Event-held minimizer of sum remaining work/rate, with finite parallelism.
    void solve(double cap,const Real& par,double streamCap){
        finish=INFINITY;next=-1;
        rate.resize(w.size());
        auto fill=[&](int group,double available){
            auto active=[&](size_t a){return group<0 || (q[a]->i==7)==bool(group);};
            double s=0;for(size_t a=0;a<w.size();a++)if(active(a)){
                rate[a]=std::sqrt(std::max(1.e-22,w[a]));s+=rate[a];
            }
            while(s>0){
                double k=available/s;bool clipped=false;s=0;
                for(size_t a=0;a<w.size();a++)if(active(a)&&rate[a]>0&&k*rate[a]>par[q[a]->i]){
                    available-=par[q[a]->i];rate[a]=-par[q[a]->i];clipped=true;
                }else if(active(a)&&rate[a]>0)s+=rate[a];
                if(!clipped){for(size_t a=0;a<w.size();a++)if(active(a)&&rate[a]>0)rate[a]*=k;break;}
            }
        };
        fill(-1,cap);
        double scan=0;
        for(size_t a=0;a<q.size();a++)if(q[a]->i==7)scan+=std::abs(rate[a]);
        if(scan>streamCap){fill(1,streamCap);fill(0,cap-streamCap);}
        for(size_t a=0;a<q.size();a++){
            rate[a]=std::abs(rate[a]);check(rate[a]>0,"cpu allocation");
            double f=t+w[a]/rate[a];if(f<finish){finish=f;next=int(a);}
        }
    }
};
}
