#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <utility>
#include <vector>

namespace r195 {

using std::size_t;

// Minimize sum_i w_i/r_i subject to sum r_i <= cap and 0 < r_i <= limits_i.
// KKT gives r_i = min(limits_i, theta * sqrt(w_i)).
inline void cpu(double cap, const std::vector<double>& remaining,
                const std::vector<double>& limits, std::vector<double>& rates) {
    using Real = long double;
    const size_t n = remaining.size();
    if (limits.size() != n || !(cap > 0))
        throw std::invalid_argument("invalid CPU allocation dimensions/capacity");
    rates.resize(n);
    if (!n) return;
    if (n == 1) {
        rates[0] = std::min(cap, limits[0]);
        return;
    }
    if (n == 2) {
        const Real a = std::sqrt(remaining[0]), b = std::sqrt(remaining[1]);
        // Evaluate both shares directly. cap - rounded_large_share can erase
        // the smaller job entirely.
        rates[0] = std::min<Real>(limits[0], std::max<Real>(cap - limits[1], cap * (a / (a + b))));
        rates[1] = std::min<Real>(limits[1], std::max<Real>(cap - limits[0], cap * (b / (a + b))));
        return;
    }
    std::vector<Real> a(n), suffix(n + 1);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    for (size_t i = 0; i < n; ++i) a[i] = std::sqrt(remaining[i]);
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        return limits[i] / a[i] < limits[j] / a[j];
    });
    // Rebuild the free weight from the tail, never subtract large frozen
    // weights from the original total.
    for (size_t k = n; k > 0; --k) suffix[k - 1] = suffix[k] + a[order[k - 1]];
    Real free = cap;
    for (size_t k = 0; k < n; ++k) {
        const size_t i = order[k];
        if (limits[i] < free * (a[i] / suffix[k])) {
            rates[i] = limits[i];
            free -= limits[i];
            continue;
        }
        for (size_t t = k; t < n; ++t) {
            const size_t j = order[t];
            rates[j] = std::min<Real>(limits[j], free * (a[j] / suffix[k]));
        }
        break;
    }
}

// Nonempty simple paths, strictly positive finite capacities and work.
// Minimize F = sum w_i/r_i with sum_{i:e in path_i} r_i <= cap_e.
// Return a relative primal-dual gap (F-D)/F. Analytic cases have zero
// gap up to floating-point roundoff. A failed solve is never accepted.
inline double allocate(const std::vector<double>& cap,
                       const std::vector<std::vector<int>>& paths,
                       const std::vector<double>& remaining,
                       std::vector<double>& rates) {
    using Real = long double;
    const size_t n = remaining.size();
    if (paths.size() != n) throw std::invalid_argument("flow/path count mismatch");
    rates.resize(n);
    if (!n) return 0;
    const auto bottleneck = [&](const std::vector<int>& path) {
        double c = cap[path.front()];
        for (int e : path) c = std::min(c, cap[e]);
        return c;
    };
    if (n == 1) {
        rates[0] = bottleneck(paths[0]);
        return 0;
    }
    if (n == 2) {
        const double x = bottleneck(paths[0]), y = bottleneck(paths[1]);
        double common = 0;
        for (int e : paths[0])
            for (int f : paths[1])
                if (e == f && (!common || cap[e] < common)) common = cap[e];
        if (!common) {
            rates[0] = x;
            rates[1] = y;
        } else {
            cpu(common, remaining, {x, y}, rates);
        }
        return 0;
    }

    // Fast certificate for independent bottlenecks: each flow traverses
    // exactly one priced edge and every priced edge is saturated.
    if (n<=64 && cap.size()<=256) {
        double pressure[256]={}, root[64];
        int key[64];
        bool active[256]={};
        for (size_t i=0;i<n;i++) {
            root[i]=std::sqrt(remaining[i]);
            for (int e:paths[i]) pressure[e]+=root[i];
        }
        for (size_t i=0;i<n;i++) {
            int h=paths[i][0];
            for (int e:paths[i])
                if (pressure[e]*cap[h]>pressure[h]*cap[e]) h=e;
            active[h]=true;
            key[i]=h;
            rates[i]=root[i]*cap[h]/pressure[h];
        }
        bool exact=true;
        for(size_t i=0;i<n;i++) for(int e:paths[i])
            if (active[e] && key[i]!=e) exact=false;
        if (exact) return 0;
    }
    // A path group of total rate R splits it in proportion to sqrt(w_i).
    // Its exact equivalent objective is A^2/R where A = sum sqrt(w_i).
    std::map<std::vector<int>, size_t> index;
    std::vector<size_t> group(n);
    std::vector<Real> a(n), weight;
    std::vector<std::vector<int>> route;
    for (size_t i = 0; i < n; ++i) {
        auto key = paths[i];
        std::sort(key.begin(), key.end());
        auto inserted = index.emplace(key, route.size());
        if (inserted.second) {
            route.push_back(std::move(key));
            weight.push_back(0);
        }
        group[i] = inserted.first->second;
        a[i] = std::sqrt(remaining[i]);
        weight[group[i]] += a[i];
    }
    const size_t m = route.size();
    std::vector<std::vector<size_t>> through(cap.size());
    std::vector<int> edges;
    std::vector<Real> bound(cap.size()), price(cap.size()), load(cap.size());
    std::vector<Real> other(m), rate(m), total(m);
    for (size_t g = 0; g < m; ++g) {
        for (int e : route[g]) {
            if (through[e].empty()) edges.push_back(e);
            through[e].push_back(g);
            bound[e] += weight[g];
        }
    }
    // Largest isolated congestion price first. Independent bottlenecks
    // (including all flows on one path) are then exact in one sweep.
    for (int e : edges) bound[e] /= cap[e];
    // Remove inequalities implied by a tighter link on every such route.
    auto all_edges = edges;
    edges.erase(std::remove_if(edges.begin(), edges.end(), [&](int e) {
        for (int f : all_edges) {
            if (e == f || cap[f] > cap[e] || through[f].size() < through[e].size()) continue;
            if (cap[f] == cap[e] && through[f].size() == through[e].size() && f>e) continue;
            if (std::includes(through[f].begin(), through[f].end(),
                              through[e].begin(), through[e].end())) return true;
        }
        return false;
    }), edges.end());
    std::sort(edges.begin(), edges.end(), [&](int e, int f) { return bound[e] > bound[f]; });

    // D(lambda) = 2 sum A_g sqrt(p_g) - sum cap_e lambda_e,
    // p_g = sum_{e in route_g} lambda_e. Each coordinate maximization
    // solves a decreasing link demand equation or lands on lambda_e = 0.
    const auto solve = [&](int e) -> Real {
        Real at_zero = 0, forced = 0;
        for (size_t g : through[e]) {
            Real b = 0;
            for (int f : route[g]) if (f != e) b += price[f];
            other[g] = b;
            if (b > 0) at_zero += weight[g] / std::sqrt(b);
            else forced += weight[g];
        }
        if (!forced && at_zero <= cap[e]) return 0;
        if (!at_zero) return bound[e] * bound[e];
        Real lo = forced / cap[e];
        lo *= lo;
        Real hi = bound[e] * bound[e];
        Real x = std::clamp(price[e], lo, hi);
        for (int it = 0; it < 112; ++it) {
            // Extremely small residual jobs can span many price decades.
            // Bisect those logarithmically before local Newton refinement.
            if (lo > 0 && hi / lo > 1e8L && x == lo)
                x = std::sqrt(lo) * std::sqrt(hi);
            Real demand = 0, slope = 0;
            for (size_t g : through[e]) {
                const Real p = other[g] + x;
                const Real r = weight[g] / std::sqrt(p);
                demand += r;
                slope += r / p;
            }
            const Real residual = demand - cap[e];
            if (std::abs(residual) <= 1e-13L * cap[e]) return x;
            if (residual > 0) lo = x;
            else hi = x;
            const Real step = x + 2 * residual / slope;
            if (lo > 0 && hi / lo > 1e8L && (step <= lo || step >= hi || step < 4 * lo))
                x = std::sqrt(lo) * std::sqrt(hi);
            else
                x = (step > lo && step < hi) ? step : (lo + hi) / 2;
        }
        throw std::runtime_error("link price equation did not converge");
    };

    // A connected set of bindings can be nearly singular even when each
    // pair alone is well conditioned. Use the negative dual Hessian to
    // accelerate a sweep. Acceptance still uses the primal-dual certificate.
    auto newton = [&] {
        std::vector<int> active;
        for(int e:edges) if(price[e]>0) active.push_back(e);
        const int k=int(active.size());
        if (k<2) return;
        std::vector<Real> h(k*k), grad(k), step(k), pressure(m), delta(m);
        for(int i=0;i<k;++i) grad[i]=-cap[active[i]];
        for(size_t g=0;g<m;g++) {
            for(int e:route[g]) pressure[g]+=price[e];
            if(!(pressure[g]>0)) return;
            Real r=weight[g]/std::sqrt(pressure[g]);
            for(int i=0;i<k;++i) if(std::binary_search(route[g].begin(),route[g].end(),active[i])) {
                grad[i]+=r;
                for(int j=0;j<=i;++j) if(std::binary_search(route[g].begin(),route[g].end(),active[j]))
                    h[i*k+j]+=r/(2*pressure[g]);
            }
        }
        // Regularized Cholesky, then two triangular substitutions.
        for(int i=0;i<k;i++) {
            h[i*k+i]*=1+1e-14L;
            for(int j=0;j<=i;j++) {
                Real a=h[i*k+j];
                for(int u=0;u<j;u++) a-=h[i*k+u]*h[j*k+u];
                if(i==j && !(a>0))return;
                h[i*k+j]=i==j?std::sqrt(a):a/h[j*k+j];
            }
            Real b=grad[i];
            for(int j=0;j<i;j++) b-=h[i*k+j]*step[j];
            step[i]=b/h[i*k+i];
        }
        Real t=1, gain=0, charge=0;
        for(int i=k-1;i>=0;i--){
            for(int j=i+1;j<k;j++) step[i]-=h[j*k+i]*step[j];
            step[i]/=h[i*k+i];
            int e=active[i];
            if(step[i]<0)t=std::min(t,-price[e]/step[i]);
            for(size_t g:through[e]) delta[g]+=step[i];
            charge+=cap[e]*step[i];
            gain+=grad[i]*step[i];
        }
        for(int trial=0;trial<24;trial++,t*=.5L) {
            Real change=-charge;
            for(size_t g=0;g<m;g++){
                Real next=pressure[g]+t*delta[g];
                if(!(next>0)){change=-1;break;}
                change+=2*weight[g]*delta[g]/(std::sqrt(next)+std::sqrt(pressure[g]));
            }
            if(change>0 && change>=.01L*gain) {
                for(int i=0;i<k;i++)price[active[i]]=std::max<Real>(0,price[active[i]]+t*step[i]);
                return;
            }
        }
    };
    for (int sweep = 0; sweep < 4096; ++sweep) {
        for (int e : edges) price[e] = solve(e);
        if(sweep>=3)newton();
        // Nearly identical active constraints converge very slowly one at
        // a time. Maximize D along (+1,-1): shared flows cancel exactly.
        if (sweep>=4 && sweep%4==0) {
            for(int e:edges) for(int f:edges) {
                if (e>=f || !price[e] || !price[f]) continue;
                bool together=false;
                for(size_t g:through[e])
                    if(std::binary_search(route[g].begin(),route[g].end(),f)) together=true;
                if (!together) continue;
                const Real both=price[e]+price[f];
                auto exclusive=[&](int h,int otherEdge,Real share) {
                    Real sum=0;
                    for(auto g:through[h]) {
                        if(std::binary_search(route[g].begin(),route[g].end(),otherEdge))continue;
                        Real p=share;
                        for(int l:route[g])if(l!=h)p+=price[l];
                        sum+=weight[g]/std::sqrt(p);
                    }
                    return sum;
                };
                Real lo=0,hi=both;
                for(int iter=0;iter<64;iter++){
                    Real mid=(lo+hi)/2;
                    if(mid==lo||mid==hi)break;
                    if(exclusive(e,f,mid)-cap[e] > exclusive(f,e,both-mid)-cap[f])
                        lo=mid;
                    else hi=mid;
                }
                price[e]=(hi+lo)/2;
                price[f]=both-price[e];
            }
        }
        for (int e : all_edges) load[e] = 0;
        for (size_t g = 0; g < m; ++g) {
            Real p = 0;
            for (int e : route[g]) p += price[e];
            if (!(p > 0)) throw std::runtime_error("unpriced path");
            total[g] = p;
            rate[g] = weight[g] / std::sqrt(p);
            for (int e : route[g]) load[e] += rate[g];
        }
        // Construct a feasible primal point for every certificate, even
        // when a later coordinate has changed an earlier link's load.
        for (size_t g = 0; g < m; ++g) {
            Real scale = 1;
            for (int e : route[g]) scale = std::min(scale, cap[e] / load[e]);
            rate[g] *= scale;
        }
        for (int e : all_edges) load[e] = 0;
        Real primal = 0, gap = 0;
        for (size_t g = 0; g < m; ++g) {
            for (int e : route[g]) load[e] += rate[g];
            const Real u = weight[g] / std::sqrt(rate[g]);
            const Real diff = u - std::sqrt(total[g] * rate[g]);
            primal += u * u;
            gap += diff * diff;
        }
        for (int e : edges) gap += price[e] * std::max<Real>(0, cap[e] - load[e]);
        const Real relative = gap / primal;
        if (relative <= 1e-10L) {
            for (size_t i = 0; i < n; ++i) {
                const size_t g = group[i];
                rates[i] = rate[g] * (a[i] / weight[g]);
                if (!(rates[i] > 0 && std::isfinite(rates[i])))
                    throw std::runtime_error("nonrepresentable flow rate");
            }
            return static_cast<double>(relative);
        }
    }
    std::ostringstream why;
    why.precision(17);
    why << "uncertified allocation";
    for (size_t g=0; g<m; ++g) {
        why << " " << (double)weight[g] << "@";
        for (int e:route[g]) if (price[e]>0) why << e << ",";
    }
    throw std::runtime_error(why.str());
}

} // namespace r195
