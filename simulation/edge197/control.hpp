#pragma once
// Diagnostic planners only. Their flow assignments never select execution
// nodes for real requests.
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

inline bool legal197(const View& v, const Mat& x) {
    if (v.n <= 0 || int(x.size()) != I) return false;
    std::vector<double> ram(v.n), disk(v.n);
    for (int i=0; i<I; ++i) {
        if (int(x[i].size()) != v.n) return false;
        bool covered = false;
        for (int j=0; j<v.n; ++j) {
            if (!x[i][j]) continue;
            if (x[i][j] != 1) return false;
            covered = true;
            ram[j] += v.mem[i];
            disk[j] += v.disk[i];
            if (!(ram[j] <= v.ram[j] && disk[j] <= v.ssd[j])) return false;
        }
        if (!covered) return false;
    }
    return true;
}

namespace control197 {
constexpr double horizon = 7200.;
constexpr double inf = std::numeric_limits<double>::infinity();
using Route = std::array<int,3>;
enum class Move { Chain, Stage, Path };
struct Traffic {
    int b, src;
    double rate;
    Route r;
    int start() const { return first[b]; }
    int size() const { return first[b+1] - first[b]; }
};
struct Choice {
    Route r{};
    double value = inf;
};

class Planner {
    const View& v;
    int n;
    Mat refs;
    std::vector<double> ram, disk, load, smoothing, scratch;
    std::vector<int> touched;
    std::vector<double> wire, startup, ab, bc;
    std::vector<Traffic> flows;

    // Queue proxy in jobs, not the simulator. Smooth continuation of the
    // single-server waiting population rho^2/(1-rho) through saturation.
    // q*(1-rho) + (mean service time / horizon)*q^2 = rho^2.
    double queue(int k, double r) const {
        const double gap = 1.-r, a = smoothing[k];
        const double root = std::sqrt(gap*gap+4.*a*r*r);
        return gap >= 0. ? 2.*r*r/(gap+root) : (root-gap)/(2.*a);
    }
    double charge(int k, double work) const {
        return queue(k, load[k]+work)-queue(k,load[k]);
    }
    double compute(int i, int j) const {
        return v.cpu[i][j]/std::min(v.par[i],v.cores[j]) + startup[i*n+j];
    }
    double transport(int u, int w, double mb) const {
        return v.lat[u][w] + mb*wire[u*n+w];
    }
    bool fits(int i, int j) const {
        return refs[i][j] || (ram[j]+v.mem[i] <= v.ram[j] && disk[j]+v.disk[i] <= v.ssd[j]);
    }
    bool fits(const Traffic& t, const Route& p) const {
        for (int a=0; a<t.size(); ++a) {
            int j = p[a], i = t.start()+a;
            if (refs[i][j]) continue;
            double m = ram[j]+v.mem[i], d = disk[j]+v.disk[i];
            for (int h=0; h<a; ++h)
                if (p[h]==j && !refs[t.start()+h][j]) {
                    m += v.mem[t.start()+h];
                    d += v.disk[t.start()+h];
                }
            if (m > v.ram[j] || d > v.ssd[j]) return false;
        }
        return true;
    }
    // A route may traverse a link several times or execute multiple stages
    // at one node. Aggregate before evaluating its nonlinear marginal price.
    template<class F>
    double visit(const Traffic& t, const Route& p, F add) const {
        double time = 0.;
        int u = t.src;
        double mb = v.in[t.b];
        for (int a=0; a<=t.size(); ++a) {
            const int j = a==t.size() ? t.src : p[a];
            time += transport(u,j,mb);
            for (int e : v.path[u][j]) add(n+e,t.rate*mb/v.link[e]);
            if (a==t.size()) break;
            const int i = t.start()+a;
            time += compute(i,j);
            add(j,t.rate*v.cpu[i][j]/v.cores[j]);
            if(i==7)add(n+v.link.size()+j,t.rate*scanSeconds);
            mb = v.out[i];
            u = j;
        }
        return t.rate*time;
    }
    double cost(const Traffic& t, const Route& p) {
        double c = visit(t,p,[&](int k, double x) {
            if (x > 0.) {
                if (!scratch[k]) touched.push_back(k);
                scratch[k] += x;
            }
        });
        for (int k : touched) {
            c += charge(k,scratch[k]);
            scratch[k] = 0.;
        }
        touched.clear();
        return c;
    }
    void apply(const Traffic& t, int sign) {
        visit(t,t.r,[&](int k, double x) {
            load[k] = std::max(0.,load[k]+sign*x);
        });
        for (int a=0; a<t.size(); ++a) {
            int i = t.start()+a, j = t.r[a];
            int count = (refs[i][j] += sign);
            if (count < 0) throw std::logic_error("negative planner references");
            if ((sign==1 && count==1) || !count) {
                ram[j] += sign*v.mem[i];
                disk[j] += sign*v.disk[i];
            }
        }
    }
    void consider(const Traffic& t, const Route& p, Choice& best) {
        if (!fits(t,p)) return;
        double score = cost(t,p);
        if (score < best.value) best = {p,score};
    }
    double leg(const Traffic& t, int u, int w, double mb) const {
        double c = t.rate*transport(u,w,mb);
        for (int e : v.path[u][w]) c += charge(n+e,t.rate*mb/v.link[e]);
        return c;
    }
    // Exhaustive full-path neighborhood. Convexity of q makes separately
    // priced segments a lower bound when the same resource recurs. Validate
    // combined RAM/SSD and charge repeated resources jointly for contenders.
    void paths(const Traffic& t, Choice& best) {
        std::array<std::vector<double>,3> host;
        for (int a=0; a<t.size(); ++a) {
            int i = t.start()+a;
            host[a].assign(n,inf);
            for (int j=0; j<n; ++j) if (fits(i,j)) {
                double z = t.rate*compute(i,j)+charge(j,t.rate*v.cpu[i][j]/v.cores[j]);
                if(i==7)z+=charge(n+v.link.size()+j,t.rate*scanSeconds);
                if (!a) z += leg(t,t.src,j,v.in[t.b]);
                if (a+1==t.size()) z += leg(t,j,t.src,v.out[i]);
                host[a][j] = z;
            }
        }
        bool three = t.size()==3;
        for (int a=0; a<n; ++a) for (int b=0; b<n; ++b) {
            ab[a*n+b] = leg(t,a,b,v.out[t.start()]);
            if (three) bc[a*n+b] = leg(t,a,b,v.out[t.start()+1]);
        }
        for (int a=0; a<n; ++a) if (host[0][a] < best.value)
            for (int b=0; b<n; ++b) {
                double prefix = host[0][a]+ab[a*n+b]+host[1][b];
                if (prefix >= best.value) continue;
                if (!three) consider(t,{a,b,0},best);
                else for (int c=0; c<n; ++c)
                    if (prefix+bc[b*n+c]+host[2][c] < best.value)
                        consider(t,{a,b,c},best);
            }
    }
    Choice choose(const Traffic& t, Move how, bool incumbent=true) {
        Choice best;
        if (incumbent) consider(t,t.r,best);
        if (how==Move::Chain) {
            for (int j=0; j<n; ++j) consider(t,{j,j,j},best);
        } else if (how==Move::Stage) {
            for (int a=0; a<t.size(); ++a) for (int j=0; j<n; ++j) {
                Route p = t.r;
                p[a] = j;
                consider(t,p,best);
            }
        } else paths(t,best);
        return best;
    }
    void single(Traffic& t, Move how) {
        apply(t,-1);
        Choice best = choose(t,how);
        if (!std::isfinite(best.value)) throw std::logic_error("lost feasible incumbent");
        t.r = best.r;
        apply(t,1);
    }
    // Release both assignments before pricing. Either insertion order can
    // exchange scarce space between businesses. Commit only the better pair.
    void exchange(Traffic& a, Traffic& b) {
        Route oldA = a.r, oldB = b.r;
        apply(b,-1);
        double value = cost(b,b.r);
        apply(a,-1);
        value += cost(a,a.r);
        Route bestA = oldA, bestB = oldB;
        for (int k=0; k<2; ++k) {
            a.r=oldA;
            b.r=oldB;
            Traffic &x=k?b:a, &y=k?a:b;
            Choice x1=choose(x,Move::Path);
            if (!std::isfinite(x1.value)) continue;
            x.r=x1.r;
            apply(x,1);
            Choice y1=choose(y,Move::Path);
            apply(x,-1);
            if (x1.value+y1.value < value) {
                y.r=y1.r;
                bestA=a.r;
                bestB=b.r;
                value=x1.value+y1.value;
            }
        }
        a.r=bestA;
        b.r=bestB;
        apply(a,1);
        apply(b,1);
    }
    // Demand quadrature. Split hotspots in proportion to rate, retaining
    // exact total mass at each ingress. Even zero-demand services require
    // coverage. No number of replicas is prescribed.
    void initialize() {
        std::vector<Traffic> tail;
        for (int b=0; b<B; ++b) {
            double sum = 0.;
            for (double l : v.demand[b]) {
                if (!(l>=0.) || !std::isfinite(l)) throw std::invalid_argument("bad demand");
                sum += l;
            }
            std::vector<Traffic> parts;
            for (int u=0; u<n; ++u) {
                double l = v.demand[b][u];
                if (l<=0.) continue;
                int count = std::max(1,int(std::ceil(n*l/sum)));
                for (int q=0; q<count; ++q) parts.push_back({b,u,l/count,{}});
            }
            if (parts.empty()) parts.push_back({b,0,0.,{}});
            auto p = std::max_element(parts.begin(),parts.end(),
                [](const Traffic& x, const Traffic& y){return x.rate<y.rate;});
            flows.push_back(*p);
            parts.erase(p);
            tail.insert(tail.end(),parts.begin(),parts.end());
        }
        std::stable_sort(tail.begin(),tail.end(),[](const Traffic& x, const Traffic& y){
            return x.rate>y.rate;
        });
        flows.insert(flows.end(),tail.begin(),tail.end());
        // One opening parcel per business before the remainder. The estate
        // guarantees B hosts each large enough to take any single chain.
        for (Traffic& t : flows) {
            Choice c = choose(t,Move::Chain,false);
            if (!std::isfinite(c.value)) throw std::runtime_error("no feasible chain placement");
            t.r=c.r;
            apply(t,1);
        }
    }

public:
    static constexpr double scanSeconds=1048576.*384*4/1e6/51200.;
    explicit Planner(const View& s) : v(s), n(s.n), refs(I,std::vector<int>(n)),
        ram(n), disk(n), load(2*n+v.link.size()), smoothing(load.size()), scratch(load.size()),
        wire(n*n), startup(I*n), ab(n*n), bc(n*n) {
        if (n<=0) throw std::invalid_argument("empty estate");
        double mb = 0.;
        for (int b=0; b<B; ++b) mb += v.in[b];
        for (int i=0; i<I; ++i) mb += v.out[i];
        mb /= B+I;
        for (int e=0; e<int(v.link.size()); ++e) {
            if (!(v.link[e]>0.)) throw std::invalid_argument("link capacity");
            smoothing[n+e] = mb/v.link[e]/horizon;
        }
        for (int u=0; u<n; ++u) for (int j=0; j<n; ++j)
            for (int e : v.path[u][j]) wire[u*n+j]=std::max(wire[u*n+j],1./v.link[e]);
        for (int j=0; j<n; ++j) {
            smoothing[n+v.link.size()+j]=scanSeconds/horizon;
            if (!(v.cores[j]>0.)) throw std::invalid_argument("compute capacity");
            for (int i=0; i<I; ++i) {
                if (!(v.par[i]>0. && v.cpu[i][j]>0.)) throw std::invalid_argument("task work");
                smoothing[j] += v.cpu[i][j]/v.cores[j]/I/horizon;
                if (v.prev[i][j]) continue;
                // Approximate standalone activation. A uniformly timed arrival
                // sees expected startup residual integral_0^H (D-t)+ dt / H.
                double delay = v.cache[i][j] ?
                    std::min(v.image[i],v.mem[i])*1.048576/2000. :
                    v.lat[0][j]+v.image[i]*1.048576*std::max({1./2000.,wire[j],1./1200.});
                double interval = std::min(delay,horizon);
                startup[i*n+j] = (delay-.5*interval)*interval/horizon;
            }
        }
    }
    Mat run(const std::string& mode) {
        if (mode!="chain" && mode!="price" && mode!="joint")
            throw std::invalid_argument("unknown planner");
        initialize();
        // Matched number of route optimizations, not matched CPU time.
        // All three begin with identical co-location and a chain sweep.
        for (auto it=flows.rbegin(); it!=flows.rend(); ++it) single(*it,Move::Chain);
        int m = int(flows.size());
        Move move = mode=="chain" ? Move::Chain : mode=="price" ? Move::Stage : Move::Path;
        for (int i=0; i<m; ++i) single(flows[i],move);
        if (move==Move::Path) {
            std::vector<bool> used(m);
            for (int i=0; i<m; ++i) if (!used[i]) {
                int partner = -1;
                double shared = -1.;
                for (int j=i+1; j<m; ++j) if (!used[j] && flows[i].b!=flows[j].b) {
                    double overlap = 0.;
                    for (int a=0; a<flows[i].size(); ++a)
                        for (int b=0; b<flows[j].size(); ++b)
                            if (flows[i].r[a]==flows[j].r[b])
                                overlap += v.cpu[flows[j].start()+b][flows[j].r[b]]*flows[j].rate;
                    if (overlap > shared) { shared=overlap; partner=j; }
                }
                if (partner >= 0) {
                    exchange(flows[i],flows[partner]);
                    used[partner]=true;
                } else {
                    single(flows[i],move);
                    single(flows[i],move);
                }
            }
        } else {
            for (auto it=flows.rbegin(); it!=flows.rend(); ++it) single(*it,move);
            for (Traffic& t : flows) single(t,move);
        }
        Mat x = refs;
        for (auto& row : x) for (int& item : row) item = item>0;
        if (!legal197(v,x)) throw std::logic_error("illegal diagnostic deployment");
        return x;
    }
};
}

inline Mat deploy(const View& v, const std::string& mode) {
    return control197::Planner(v).run(mode);
}
