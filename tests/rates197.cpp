#include "../simulation/edge197/rates.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>

using namespace std;
using Paths = vector<vector<int>>;
using Doubles = vector<double>;

static double worst_gap = 0;
static vector<double> check(const Doubles& c, const Paths& p, const Doubles& w,
                            const Doubles& oracle = {}) {
    vector<double> f;
    double gap;
    try { gap = solve_flows(c,p,w,f); }
    catch (...) {
        cerr<<setprecision(17)<<"cap";
        for (auto a:c) cerr<<" "<<a;
        cerr<<endl;
        for (size_t i=0; i<w.size(); ++i) {
            cerr<<w[i]<<" : ";
            for(int e:p[i]) cerr<<e<<" ";
            cerr<<endl;
        }
        throw;
    }
    assert(gap >= 0 && gap < 1e-10 && f.size() == w.size());
    worst_gap = max(worst_gap,gap);
    vector<long double> load(c.size());
    long double primal = 0, exact = 0;
    for (size_t i = 0; i < f.size(); ++i) {
        assert(f[i] > 0 && isfinite(f[i]));
        for (int e : p[i]) load[e] += f[i];
        primal += (long double)w[i]/f[i];
        if (!oracle.empty()) {
            exact += (long double)w[i]/oracle[i];
            assert(abs(f[i]-oracle[i]) <= 3e-6*oracle[i]);
        }
    }
    for (size_t e = 0; e < c.size(); ++e) assert(load[e] <= c[e]);
    if (!oracle.empty()) assert(abs(primal-exact) <= exact*(gap+1e-14));
    return f;
}

int main() {
    check({}, {}, {});
    check({1,2},{{1,0}},{3},{1});
    check({1,2},{{0},{1}},{8,1},{1,2});
    check({10,5},{{0,1},{0,1}},{1,16},{1,4});
    check({2,2},{{0},{1},{0,1}},{1,1,2},{1,1,1});
    check({2,100},{{0},{1},{0,1}},{1,1,1+1.0/(99*99)},{1,99,1});
    // Dependent rows, including a nearly slack constraint.
    check({2,2,2,2+1e-9},{{0,2},{0,3},{1,2},{1,3}},{2,1,3,2},{1,1,1,1});
    for (double a : {1e-2,1e-4,1e-6,1e-8,1e-10}) {
        check({1+a,1+2*a},{{0},{1},{0,1}},{a*a,4*a*a,2});
        check({1,1+a},{{0,1},{1}},{1,1e-24});
    }
    // Manufacture KKT points using positive link multipliers and a chosen
    // flow vector, independent of the solver's iterations.
    mt19937_64 rng(197);
    auto u = [&](){return generate_canonical<double,53>(rng);};
    for (int k=0; k<10000; ++k) {
        const int m=1+rng()%20, n=1+rng()%50;
        Doubles c(m), w(n), f(n), lambda(m);
        Paths p(n);
        for (double& l : lambda) l=0.1+u();
        for (int i=0; i<n; ++i) {
            f[i]=0.2+u();
            int len=1+rng()%min(6,m);
            while (int(p[i].size())<len) {
                int e=rng()%m;
                if (find(p[i].begin(),p[i].end(),e)==p[i].end()) {
                    p[i].push_back(e);
                    c[e]+=f[i];
                    w[i]+=f[i]*f[i]*lambda[e];
                }
            }
        }
        try {
            check(c,p,w,f);
            for (double& a : c) a=exp(10*u()-5);
            for (double& a : w) a=exp(24*u()-12);
            check(c,p,w);
        } catch (const exception& e) {
            cerr<<"random case "<<k<<" "<<e.what()<<endl;
            throw;
        }
    }
    // Traffic fan-out with nearly coincident cuts, an exactly duplicate
    // bottleneck, tiny residual transfers, and a 250-link background.
    for (int k=0; k<200; ++k) {
        Doubles c(250), w(150);
        Paths p(150);
        for (double& a:c) a = 0.25 + 10*u();
        c[0]=c[1]=12;
        c[2]=12+pow(0.1,1+k%14);
        for (int i=0; i<150; ++i) {
            if(i != 0) p[i]={0,1};
            if(i != 1) p[i].push_back(2);
            for (int j=0; j<4; ++j) p[i].push_back(3+60*j+rng()%60);
            w[i] = i<2 ? pow(0.1,1+k%22) : exp(18*u()-9);
        }
        check(c,p,w);
    }
    const int n=100000;
    Paths p(n, {0,1});
    Doubles w(n,1);
    for (int i=0; i<n; ++i) if (i%2) p[i]={1,2};
    auto t=chrono::steady_clock::now();
    check({1,1.75,1},p,w,Doubles(n,1.75/n));
    cout << "analytic and near-dependent checks, 10000 KKT, 10000 random and 200 fan-out cases passed"
         << ", 100000 shared flows " << chrono::duration<double,milli>(chrono::steady_clock::now()-t).count()
         << " ms, largest gap " << setprecision(12) << worst_gap << endl;
    for (int active : {1,2,5,150}) for (int common : {0,1}) {
        if (active == 1 && common) continue;
        Paths paths(active);
        Doubles weights(active,1), caps(250,100), rates;
        for (int i=0;i<active;++i) {
            for (int j=0;j<5;++j) paths[i].push_back((i*5+j)%245);
            if (common) paths[i].push_back(249);
        }
        const int reps = active<10 ? 100000 : 5000;
        t=chrono::steady_clock::now();
        for(int i=0;i<reps;++i) {
            weights[0]=0.1+(i%23);
            solve_flows(caps,paths,weights,rates);
        }
        cout << active << " flows common=" << common << " ns/solve "
             << chrono::duration<double,nano>(chrono::steady_clock::now()-t).count()/reps << endl;
    }
}
