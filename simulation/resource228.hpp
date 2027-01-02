#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <numeric>
using namespace std;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using Vec=vector<double>;
using List=vector<int>;
inline void need(bool x,const char *msg){ if(!x) throw runtime_error(msg); }

// Smooth dual central path. Used only if coordinate maximization stalls.
// Minimize cap.p - 2 sum sqrt(w A'p) - mu sum log(p).
inline int interior(const Vec &work,const vector<List> &users,const Vec &cap,Vec &rate,double &gap){
    int m=cap.size(),n=work.size();
    Vec y(m),p(n),load(m),g(m),h(m*m),scale(m);
    double unit=0;
    for(int e=0;e<m;e++){
        double s=0;
        for(int i:users[e])s+=sqrt(work[i]);
        y[e]=max(1.e-25,(s/cap[e])*(s/cap[e]));
        unit=max(unit,y[e]*cap[e]);
    }
    double mu=unit*.1;
    for(int it=0;it<700;it++){
        fill(p.begin(),p.end(),0.);
        double dual=0,primal=0,ratio=1;
        for(int e=0;e<m;e++){
            dual-=cap[e]*y[e];
            for(int i:users[e])p[i]+=y[e];
        }
        for(int i=0;i<n;i++){
            rate[i]=sqrt(work[i]/p[i]);
            primal+=work[i]/rate[i];
        }
        dual+=2*primal;
        for(int e=0;e<m;e++){
            load[e]=0;
            for(int i:users[e])load[e]+=rate[i];
            ratio=max(ratio,load[e]/cap[e]);
            g[e]=cap[e]-load[e]-mu/y[e];
        }
        gap=(primal*ratio-dual)/max(primal*ratio,1e-12);
        if(gap>=-1e-12&&gap<2e-11){
            for(auto &v:rate)v/=ratio;
            for(auto &v:load)v/=ratio;
            for(int i=0;i<n;i++){
                double spare=1e100;
                for(int e=0;e<m;e++)if(find(users[e].begin(),users[e].end(),i)!=users[e].end())
                    spare=min(spare,max(0.,cap[e]-load[e]));
                rate[i]+=spare;
                for(int e=0;e<m;e++)if(find(users[e].begin(),users[e].end(),i)!=users[e].end())load[e]+=spare;
            }
            return 256+it;
        }
        fill(h.begin(),h.end(),0.);
        for(int e=0;e<m;e++){
            for(int b=0;b<=e;b++)for(int i:users[e])
                if(find(users[b].begin(),users[b].end(),i)!=users[b].end())
                    h[e*m+b]+=.5*rate[i]/p[i];
            h[e*m+e]+=mu/(y[e]*y[e]);
            scale[e]=1/sqrt(h[e*m+e]);
        }
        // Symmetric diagonal scaling. Regularization affects direction only.
        for(int e=0;e<m;e++){
            for(int b=0;b<=e;b++){
                double v=h[e*m+b]*scale[e]*scale[b];
                for(int a=0;a<b;a++)v-=h[e*m+a]*h[b*m+a];
                h[e*m+b]=b==e?sqrt(max(1e-15,v+1.e-14)):v/h[b*m+b];
            }
        }
        Vec d(m),dp(n);
        for(int e=0;e<m;e++){
            double v=-g[e]*scale[e];
            for(int a=0;a<e;a++)v-=h[e*m+a]*d[a];
            d[e]=v/h[e*m+e];
        }
        for(int e=m-1;e>=0;e--){
            for(int a=e+1;a<m;a++)d[e]-=h[a*m+e]*d[a];
            d[e]/=h[e*m+e];
        }
        double slope=0,alpha=1;
        for(int e=0;e<m;e++){
            d[e]*=scale[e];slope+=g[e]*d[e];
            if(d[e]<0)alpha=min(alpha,-.99*y[e]/d[e]);
            for(int i:users[e])dp[i]+=d[e];
        }
        if(-slope<.03*mu&&mu>unit*1.e-15){mu*=.1;continue;}
        for(int trial=0;trial<48;trial++){
            // Stable Bregman remainder of each square-root and barrier term.
            double diff=alpha*slope;
            for(int i=0;i<n;i++){
                double z=alpha*dp[i]/p[i],t=z/(sqrt(max(0.,1+z))+1);
                diff+=work[i]/rate[i]*t*t;
            }
            for(int e=0;e<m;e++){
                double z=alpha*d[e]/y[e];diff+=mu*(z-log1p(z));
            }
            if(diff<=.01*alpha*slope)break;
            alpha*=.5;
        }
        for(int e=0;e<m;e++)y[e]+=alpha*d[e];
    }
    throw runtime_error("dual certificate not converged");
}

// Strictly convex path allocation. Edges here use local component indices.
// Adding a private upper bound min(C_e) is redundant and accelerates dual updates.
inline int allocate(const Vec &work,const vector<List> &users,const Vec &cap,Vec &rate,double &gap){
    int n=work.size(),m=cap.size();
    Vec root(n),limit(n,1e100),cost(n),price(m),load(m);
    for(int i=0;i<n;i++){
        need(work[i]>0,"nonpositive flow");root[i]=sqrt(work[i]);
    }
    for(int e=0;e<m;e++){
        need(cap[e]>0,"capacity");
        for(int i:users[e])limit[i]=min(limit[i],cap[e]);
    }
    rate=limit;
    gap=0;
    auto loads=[&](){
        double ratio=1;
        for(int e=0;e<m;e++){
            double sum=0;
            for(int i:users[e])sum+=rate[i];
            load[e]=sum;
            ratio=max(ratio,sum/cap[e]);
        }
        return ratio;
    };
    if(loads()<=1) return 0;
    if(n==2){
        double shared=1e100;
        for(int e=0;e<m;e++)if(users[e].size()==2)shared=min(shared,cap[e]);
        rate[0]=clamp(shared*root[0]/(root[0]+root[1]),shared-limit[1],limit[0]);
        rate[1]=min(limit[1],shared-rate[0]);
        return 1;
    }
    List order;
    for(int e=0;e<m;e++)if(load[e]>cap[e]) order.push_back(e);
    // A constraint that fits all private maxima cannot bind after reducing
    // any flow. Disjoint remaining constraints have independent capped KKT
    // solutions. This path changes neither event times nor the optimization.
    bool disjoint=true;
    for(int e:order)for(int i:users[e])if(cost[i]++)disjoint=false;
    fill(cost.begin(),cost.end(),0.);
    if(disjoint){
        for(int e:order){
            double remaining=cap[e];
            List active=users[e];
            while(!active.empty()){
                double s=0;
                for(int i:active)s+=root[i];
                double factor=remaining/s;
                bool hit=false;
                for(size_t j=0;j<active.size();){
                    int i=active[j];
                    if(root[i]*factor>=limit[i]){
                        remaining-=limit[i];
                        active[j]=active.back();active.pop_back();hit=true;
                    }else j++;
                }
                if(!hit){
                    for(int i:active)rate[i]=root[i]*factor;
                    break;
                }
            }
        }
        if(loads()<=1.+1.e-13 && *min_element(rate.begin(),rate.end())>0.)return 1;
        rate=limit;loads();
    }
    sort(order.begin(),order.end(),[&](int a,int b){return load[a]/cap[a]>load[b]/cap[b];});
    for(int iter=1;iter<=256;iter++){
        for(int e:order){
            double sum=0;
            for(int i:users[e]){
                cost[i]=max(0.,cost[i]-price[e]);sum+=root[i];
            }
            auto test=[&](double p){
                double z=0;
                for(int i:users[e])z+=min(limit[i],root[i]/sqrt(max(1e-300,cost[i]+p)));
                return z>cap[e];
            };
            double lo=0,hi=0;
            if(test(0)){
                hi=(sum/cap[e])*(sum/cap[e]);
                for(int k=0;k<54;k++){
                    double mid=(lo+hi)*.5;
                    if(test(mid))lo=mid;else hi=mid;
                }
            }
            price[e]=hi;
            for(int i:users[e])cost[i]+=hi;
        }
        // Near-coincident bottlenecks make single-coordinate descent ill conditioned.
        // Transfer price between a pair, optimizing exactly along that feasible line.
        // The terms due to shared paths cancel in its derivative.
        if(iter%8==0) for(int e:order)for(int f:order)if(e<f&&(price[e]+price[f])>0){
            bool overlap=false;
            vector<int> sign(n);
            for(int i:users[e])sign[i]++;
            for(int i:users[f]){if(sign[i])overlap=true;sign[i]--;}
            if(!overlap)continue;
            auto derivative=[&](double step){
                double sum=cap[f]-cap[e];
                for(int i=0;i<n;i++)if(sign[i])
                    sum+=sign[i]*min(limit[i],root[i]/sqrt(max(1.e-300,cost[i]+step*sign[i])));
                return sum;
            };
            double lo=-price[e],hi=price[f];
            if(derivative(lo)<=0)hi=lo;
            else if(derivative(hi)>=0)lo=hi;
            else for(int k=0;k<55;k++){
                double mid=.5*(lo+hi);
                if(derivative(mid)>0)lo=mid;else hi=mid;
            }
            price[e]+=lo;price[f]-=lo;
            for(int i=0;i<n;i++)cost[i]=max(0.,cost[i]+lo*sign[i]);
        }
        fill(cost.begin(),cost.end(),0.);
        double dual=0,primal=0;
        for(int e:order){
            dual-=price[e]*cap[e];
            for(int i:users[e])cost[i]+=price[e];
        }
        for(int i=0;i<n;i++){
            rate[i]=min(limit[i],root[i]/sqrt(max(cost[i],1e-300)));
            primal+=work[i]/rate[i];
            dual+=work[i]/rate[i]+cost[i]*rate[i];
        }
        double scale=loads();
        gap=(primal*scale-dual)/max(primal*scale,1.e-12);
        if(gap<2e-11 && gap>=-1.e-12){
            for(auto &v:rate)v/=scale;
            loads();
            for(int i=0;i<n;i++){
                double slack=1e100;
                for(int e=0;e<m;e++)if(find(users[e].begin(),users[e].end(),i)!=users[e].end())
                    slack=min(slack,max(0.,cap[e]-load[e]));
                rate[i]+=slack;
                for(int e=0;e<m;e++)if(find(users[e].begin(),users[e].end(),i)!=users[e].end())
                    load[e]+=slack;
            }
            need(loads()<=1+1e-11,"capacity residual");
            return iter;
        }
    }
    return interior(work,users,cap,rate,gap);
}

API int solve228(int n,int m,const double* w,const double* c,const int* a,double* out){
    try {
        vector<List> users(m);Vec rate;
        for(int e=0;e<m;e++)for(int i=0;i<n;i++)if(a[e*n+i])users[e].push_back(i);
        int it=allocate(Vec(w,w+n),users,Vec(c,c+m),rate,out[n]);
        copy(rate.begin(),rate.end(),out);
        return it;
    } catch(...){return -1;}
}
