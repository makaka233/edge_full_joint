// Price a candidate by the difference of learned per-resource exposures.
// No optimizer, deployment generator, masks, request stream, or templates here.
#include "flow.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace e192 {
extern thread_local std::string error;
struct Decision {
    int n,e,t=0;
    Flow f;
    std::vector<double> table,old;
    std::vector<int> row,col;
    Decision(int nodes,int edges,const int* route,const int* dest,const int* entry,
        const double* work,const double* mb,const double* cap,const double* rates,const double* curve)
        :n(nodes),e(edges),f(nodes,edges,route,dest,entry,work,mb,cap,rates),
         table(curve,curve+1026),old(n+e),row(22),col(n) {}
    double estimate(int r,double x) const {
        if(x<-1.e-7 || !std::isfinite(x))throw std::runtime_error("invalid marginal");
        x=std::max(x,0.);
        double u=512.*x/(1+x);
        int j=std::min(511,int(u));
        const double* k=table.data()+(r>=n?513:0)+j;
        return k[0]+(u-j)*(k[1]-k[0]);
    }
    void next(int prev,const std::uint8_t* mask,double* out,double* load) {
        if(prev>=0){
            if(prev>=22*n || !t)throw std::runtime_error("invalid cell");
            int i=prev/n,j=prev%n;
            f.add(i,j);++row[i];++col[j];
        }
        ++t;
        for(int r=0;r<n+e;++r){
            load[r]=f.load[r];old[r]=estimate(r,load[r]);
        }
        double k=std::log1p((t-1)/22.);
        for(int i=0;i<22;++i)for(int j=0;j<n;++j){
            if(!mask[i*n+j])continue;
            auto* v=out+5*(i*n+j);
            v[0]=std::log1p(row[i]);v[1]=std::log1p(col[j]);v[2]=k;
            double delta[2]={};
            f.delta(i,j,[&](int r,double add){
                delta[r>=n]+=estimate(r,load[r]+add)-old[r];
            });
            v[3]=std::asinh(delta[0]*40.);
            v[4]=std::asinh(delta[1]*40.);
        }
    }
};
}
using namespace e192;
EXPORT void* e192_flow(int n,int e,const int* route,const int* dst,const int* entry,
    const double* work,const double* mb,const double* cap,const double* rates,const double* curve){
    try{return new Decision(n,e,route,dst,entry,work,mb,cap,rates,curve);}
    catch(const std::exception& x){error=x.what();return nullptr;}
}
EXPORT int e192_next(Decision* d,int prev,const std::uint8_t* mask,double* out,double* load) {
    try{d->next(prev,mask,out,load);return 0;}
    catch(const std::exception& x){error=x.what();return -1;}
}
EXPORT void e192_finish(Decision* d){delete d;}
