#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// Rates are end-to-end, so a flow consumes the same rate on each of its
// directed links. All weights and the capacities of traversed links must be
// strictly positive. Paths are nonempty and contain each link at most once.
namespace rates197 {
using Real = long double;
using Path = std::vector<int>;

struct PathHash {
    std::size_t operator()(const Path& path) const {
        std::size_t hash = 0;
        for (int e : path) hash = 1000003 * hash + std::size_t(e) + 1;
        return hash;
    }
};

struct Route {
    Path links;
    Real q;               // sum of sqrt(remaining bytes)
    Real price = 0;       // sum of link multipliers
    Real x = 0;           // total rate before primal feasibility correction
};

struct Link {
    Real cap = 0, lambda = 0, load = 0, scale = 1;
    int row = -1;
};

// The Hessian restricted to free links is a Gram matrix. Scale to a unit
// diagonal. Extremely close or exactly dependent cuts can make it singular.
// A diagonal shift only changes the search direction, never the objectives
// or the test for convergence.
inline void direction(std::vector<Real>& matrix, std::vector<Real>& rhs,
                      std::vector<Real>& scale) {
    const int n = int(rhs.size());
    scale.resize(n);
    for (int i = 0; i < n; ++i) {
        scale[i] = 1 / std::sqrt(matrix[i*n+i]);
        rhs[i] *= scale[i];
    }
    // The upper triangle retains the original entries for a shifted retry.
    for (Real shift : {Real(0), Real(1e-14L), Real(1e-10L), Real(1e-6L)}) {
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            for (int j = 0; j <= i; ++j) {
                Real a = i == j ? 1 + shift : matrix[j*n+i] * scale[i] * scale[j];
                for (int k = 0; k < j; ++k) a -= matrix[i*n+k] * matrix[j*n+k];
                if (i == j) {
                    if (!(a > 1e-16L)) { ok = false; break; }
                    matrix[i*n+j] = std::sqrt(a);
                } else matrix[i*n+j] = a / matrix[j*n+j];
            }
        }
        if (!ok) continue;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) rhs[i] -= matrix[i*n+j]*rhs[j];
            rhs[i] /= matrix[i*n+i];
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) rhs[i] -= matrix[j*n+i]*rhs[j];
            rhs[i] /= matrix[i*n+i];
        }
        for (int i = 0; i < n; ++i) rhs[i] *= scale[i];
        return;
    }
    throw std::runtime_error("rates197: dual Hessian factorization failed");
}

// Minimize sum_g q_g^2 / x_g. The dual lower bound is
//    D = 2 sum_g q_g sqrt(p_g) - sum_e lambda_e cap_e,
//    p_g = sum_{e in g} lambda_e,   lambda >= 0.
// At a positive price the Lagrangian minimizer is x_g=q_g/sqrt(p_g).
// The dual gradient is load-cap, and -D'' is a sum of rank-one matrices.
// Solve independent components separately so even a small isolated network
// must meet the relative accuracy criterion.
inline Real component(std::vector<Link>& links, std::vector<Route>& routes,
                      const std::vector<int>& edges, const std::vector<int>& ids) {
    std::vector<int> free;
    std::vector<Real> h, d, scaling, dp;
    for (int it = 0; it < 512; ++it) {
        Real dual = 0;
        for (int e : edges) links[e].load = 0;
        for (int g : ids) {
            Route& r = routes[g];
            r.price = 0;
            for (int e : r.links) r.price += links[e].lambda;
            if (!(r.price > 0)) throw std::runtime_error("rates197: zero route price");
            r.x = r.q / std::sqrt(r.price);
            dual += 2 * r.price * r.x;
            for (int e : r.links) links[e].load += r.x;
        }
        for (int e : edges) {
            Link& l = links[e];
            dual -= l.cap * l.lambda;
            l.scale = std::min(Real(1), l.cap/l.load);
        }
        // A feasible primal witness at *every* iterate. This scaling is only
        // for certification. Iteration continues until P and D agree.
        Real primal = 0;
        for (int g : ids) {
            const Route& r = routes[g];
            Real s = 1;
            for (int e : r.links) s = std::min(s, links[e].scale);
            primal += r.price * r.x / s;
        }
        if (primal - dual <= 2e-13L * primal) return dual;

        free.clear();
        for (int e : edges) {
            Link& l = links[e];
            l.row = -1;
            if (l.lambda > 0 || l.load > l.cap) free.push_back(e);
        }
        // A link with zero multiplier may enter, but cannot move negative.
        // Re-solve on the smaller face if its Newton direction points out.
        for (;;) {
            const int n = int(free.size());
            if (!n) throw std::runtime_error("rates197: empty dual face");
            h.assign(std::size_t(n)*n, 0);
            d.resize(n);
            for (int i = 0; i < n; ++i) {
                Link& l = links[free[i]];
                l.row = i;
                d[i] = l.load - l.cap;
            }
            for (int g : ids) {
                const Route& r = routes[g];
                const Real a = r.x / (2 * r.price);
                for (int e : r.links) if (links[e].row >= 0)
                    for (int f : r.links) if (links[f].row >= links[e].row)
                        h[links[e].row*n+links[f].row] += a;
            }
            direction(h, d, scaling);
            int keep = 0;
            for (int i = 0; i < n; ++i) {
                Link& l = links[free[i]];
                if (l.lambda == 0 && d[i] <= 0) l.row = -1;
                else free[keep++] = free[i];
            }
            if (keep == n) break;
            free.resize(keep);
        }
        Real step = 1, gain = 0;
        for (int e : free) {
            const Link& l = links[e];
            const Real a = d[l.row];
            if (a < 0) step = std::min(step, -l.lambda / a);
            gain += a * (l.load - l.cap);
        }
        if (!(gain > 0)) throw std::runtime_error("rates197: non-ascent direction");
        dp.clear();
        for (int g : ids) {
            Real v = 0;
            for (int e : routes[g].links) if (links[e].row >= 0) v += d[links[e].row];
            dp.push_back(v);
        }
        // Exact concavity remainder, avoiding subtraction of almost equal
        // dual objectives. Backtrack to guarantee a positive price and
        // at least 1/8 of the predicted first-order improvement.
        for (;;) {
            bool ok = true;
            Real loss = 0;
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const Route& r = routes[ids[j]];
                const Real z = step * dp[j] / r.price;
                // Do not drive a whole route to zero (including a rounded
                // boundary step). At most 100x rate growth per iteration.
                if (z <= -0.9999L) { ok = false; break; }
                const Real b = z / (1 + std::sqrt(1 + z));
                loss += r.price * r.x * b * b;
            }
            if (ok && loss <= 0.875L * step * gain) break;
            step *= 0.5L;
            if (!(step > 0)) throw std::runtime_error("rates197: line search failed");
        }
        for (int e : free) {
            Link& l = links[e];
            const Real a = d[l.row];
            if (a < 0 && -l.lambda / a <= step) l.lambda = 0;
            else l.lambda = std::max(Real(0), l.lambda + step*a);
        }
    }
    throw std::runtime_error("rates197: primal-dual gap not closed after 512 iterations");
}

inline int root(std::vector<int>& parent, int i) {
    while (i != parent[i]) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}
// Return (P-D)/P, recomputing P from the actual unaggregated double rates.
// In particular, the result is not a norm of an iterative solver residual.
inline double solve_impl(const std::vector<double>& cap,
                         const std::vector<std::vector<int>>& paths,
                         const std::vector<double>& w,
                         std::vector<double>& rate) {
    const std::size_t n = w.size();
    if (paths.size() != n) throw std::invalid_argument("rates197: inconsistent input size");
    rate.resize(n);
    if (!n) return 0;
    auto capacity = [&](int e) {
        if (e < 0 || std::size_t(e) >= cap.size() || !(cap[e] > 0) || !std::isfinite(cap[e]))
            throw std::invalid_argument("rates197: invalid edge or capacity");
        return cap[e];
    };
    if (n == 1) {
        if (paths[0].empty() || !(w[0] > 0) || !std::isfinite(w[0]))
            throw std::invalid_argument("rates197: invalid single flow");
        rate[0] = capacity(paths[0][0]);
        for (int e : paths[0]) rate[0] = std::min(rate[0], capacity(e));
        return 0;
    }
    if (n <= 12 && cap.size() <= 512) {
        // Most events see a handful of flows. Avoid all scratch allocations
        // on disjoint paths and when the optimal cuts do not overlap.
        std::uint16_t mask[512] = {};
        bool disjoint = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (paths[i].empty() || !(w[i] > 0) || !std::isfinite(w[i]))
                throw std::invalid_argument("rates197: invalid flow");
            double limit = std::numeric_limits<double>::max();
            for (int e : paths[i]) {
                limit = std::min(limit,capacity(e));
                if (mask[e]) disjoint = false;
                mask[e] |= std::uint16_t(1u << i);
            }
            rate[i] = limit;
        }
        if (disjoint) return 0;
        Real qsmall[12], price[12], sum[512];
        for (std::size_t i = 0; i < n; ++i) {
            qsmall[i] = std::sqrt(Real(w[i]));
            for (int e : paths[i]) {
                if (mask[e] & ((1u<<i)-1)) sum[e] += qsmall[i];
                else sum[e] = qsmall[i];
            }
        }
        unsigned covered = 0;
        int owner[12];
        bool exact = true;
        for (std::size_t i = 0; i < n; ++i) {
            int best = -1;
            price[i] = 0;
            for (int e : paths[i]) {
                const Real v = sum[e] / cap[e];
                if (v > price[i] || (v == price[i] && e < best)) {
                    best = e;
                    price[i] = v;
                }
            }
            // Every member of a cut must select that same bottleneck.
            if (best < 0) { exact = false; break; }
            if (covered & (1u << i)) {
                if (best != owner[i]) { exact = false; break; }
            } else {
                if (mask[best] & covered) { exact = false; break; }
                for (std::size_t j = i; j < n; ++j)
                    if (mask[best] & (1u << j)) owner[j] = best;
                covered |= mask[best];
            }
        }
        if (exact) {
            Real primal = 0, dual = 0;
            for (std::size_t i = 0; i < n; ++i) {
                rate[i] = double((1 - 4 * std::numeric_limits<double>::epsilon())
                                 * qsmall[i] / price[i]);
                primal += Real(w[i])/rate[i];
                dual += qsmall[i]*price[i];
            }
            const Real gap = (primal-dual)/primal;
            if (std::isfinite(gap) && gap >= -1e-12L && gap < 1e-12L)
                return double(std::max(Real(0), gap));
        }
    }
    std::vector<Link> links(cap.size());
    std::vector<int> used, index(n);
    std::vector<Route> routes;
    std::vector<Real> q(n);
    std::unordered_map<Path, int, PathHash> by_path;
    // For large batches hash equivalent resource sets. Cauchy-Schwarz
    // gives min sum_i w_i/f_i = (sum_i sqrt(w_i))^2 / x for a fixed total x.
    for (std::size_t i = 0; i < n; ++i) {
        if (paths[i].empty() || !(w[i] > 0) || !std::isfinite(w[i]))
            throw std::invalid_argument("rates197: invalid flow");
        q[i] = std::sqrt(Real(w[i]));
        index[i] = int(routes.size());
        if (n > 12) {
            Path key = paths[i];
            std::sort(key.begin(), key.end());
            const auto p = by_path.emplace(std::move(key), index[i]);
            if (!p.second) {
                index[i] = p.first->second;
                routes[index[i]].q += q[i];
                continue;
            }
        }
        routes.push_back({paths[i], q[i]});
    }
    std::vector<int> parent(cap.size());
    for (const Route& r : routes) {
        for (int e : r.links) {
            const Real c = capacity(e);
            if (!links[e].cap) {
                used.push_back(e);
                links[e].cap = c;
                parent[e] = e;
            }
            links[e].load += r.q;
            const int a = root(parent, r.links.front());
            const int b = root(parent, e);
            if (a != b) parent[b] = a;
        }
    }
    // Seed one bottleneck per route. On disjoint paths and common single
    // bottlenecks these prices are already optimal (no Newton step).
    for (int e : used) links[e].load /= links[e].cap;
    for (const Route& r : routes) {
        int best = r.links.front();
        for (int e : r.links) if (links[e].load > links[best].load) best = e;
        links[best].lambda = links[best].load * links[best].load;
    }
    struct Network { std::vector<int> edges, ids; };
    std::vector<Network> components;
    for (int e : used) {
        Link& head = links[root(parent,e)];
        if (head.row < 0) {
            head.row = int(components.size());
            components.emplace_back();
        }
        components[head.row].edges.push_back(e);
    }
    for (int g = 0; g < int(routes.size()); ++g)
        components[links[root(parent,routes[g].links.front())].row].ids.push_back(g);
    Real dual = 0;
    for (const Network& net : components)
        dual += component(links, routes, net.edges, net.ids);
    for (Route& r : routes) {
        Real s = 1;
        for (int e : r.links) s = std::min(s, links[e].scale);
        r.x *= s / r.q;
    }
    const Real margin = 4 * std::numeric_limits<double>::epsilon()
                      + 4 * n * std::numeric_limits<Real>::epsilon();
    Real primal = 0;
    for (std::size_t i = 0; i < n; ++i) {
        rate[i] = double((1 - margin) * q[i] * routes[index[i]].x);
        if (!(rate[i] > 0) || !std::isfinite(rate[i]))
            throw std::runtime_error("rates197: rate outside representable range");
        primal += Real(w[i])/rate[i];
    }
    const Real gap = (primal-dual)/primal;
    if (!std::isfinite(gap) || gap > 1e-10L || gap < -1e-10L)
        throw std::runtime_error("rates197: invalid primal-dual certificate");
    return double(std::max(Real(0), gap));
}
} // namespace rates197

inline double solve_flows(const std::vector<double>& cap,
                          const std::vector<std::vector<int>>& paths,
                          const std::vector<double>& w,
                          std::vector<double>& rate) {
    return rates197::solve_impl(cap,paths,w,rate);
}
