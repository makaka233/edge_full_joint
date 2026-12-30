#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

// Snapshot optimizer for end-to-end fluid transfers. Each hop consumes the
// same rate. No queues, scheduling choices or future arrivals are inferred.
namespace net199 {
namespace detail {
struct Link {
    int id, begin = 0, count = 0;
    double cap, sum = 0, price = 0, load = 0;
    explicit Link(int k, double c) : id(k), cap(c) {}
};

struct Workspace {
    std::vector<int> index, incidence, order, active, row;
    std::vector<Link> links;
    std::vector<double> w, upper, p, base, x, scale, h, d, diag, trial;
};

// Single-coordinate exact maximization. For y=1/sqrt(price) each rate
// min(upper, w*y/sqrt(1+base*y^2)) is concave increasing. Newton from
// cap/sum(w) stays below the root, even when an upper bound becomes active.
inline void coordinate(Workspace& a, Link& e,
                       const std::vector<std::vector<int>>& paths) {
    double free_load = 0;
    const int end = e.begin + e.count;
    for (int k = e.begin; k < end; ++k) {
        const int i = a.incidence[k];
        double b = a.p[i] - e.price;
        if (e.price > 0 && b < 1e-8 * e.price) {
            b = 0;
            for (int j : paths[i])
                if (j != e.id) b += a.links[a.index[j]].price;
        }
        a.base[i] = b;
        free_load += b > 0 ? std::min(a.upper[i], a.w[i] / std::sqrt(b)) : a.upper[i];
    }
    double price = 0;
    if (free_load > e.cap) {
        double y = e.cap / e.sum;
        for (int step = 0; step < 96; ++step) {
            double load = 0, slope = 0;
            for (int k = e.begin; k < end; ++k) {
                const int i = a.incidence[k];
                const double t = 1 + a.base[i] * y * y;
                const double z = a.w[i] / std::sqrt(t);
                if (z * y < a.upper[i]) {
                    load += z * y;
                    slope += z / t;
                } else load += a.upper[i];
            }
            price = 1 / (y * y);
            if (load >= e.cap * (1 - 2e-14) || !(slope > 0)) break;
            y += (e.cap - load) / slope;
        }
    }
    e.price = price;
    for (int k = e.begin; k < end; ++k) {
        const int i = a.incidence[k];
        a.p[i] = a.base[i] + price;
    }
}

// A dense step only on the current positive-price bottlenecks. Diagonal
// scaling, damping and backtracking allow duplicate / near-dependent rows.
// Coordinate maximizations remain valid if this acceleration is skipped.
inline void accelerate(Workspace& a, const std::vector<std::vector<int>>& paths,
                       bool& dropped) {
    a.active.clear();
    a.row.assign(a.links.size(), -1);
    for (int j : a.order) if (a.links[j].price > 0) {
        a.row[j] = static_cast<int>(a.active.size());
        a.active.push_back(j);
    }
    const int m = static_cast<int>(a.active.size());
    if (m <= 1 || m > 256) return;
    a.h.assign(m*m, 0);
    a.d.resize(m);
    a.diag.resize(m);
    auto& h = a.h;
    auto& d = a.d;
    for (int r = 0; r < m; ++r) {
        const Link& e = a.links[a.active[r]];
        d[r] = e.load - e.cap;
        for (int k = e.begin; k < e.begin + e.count; ++k) {
            const int i = a.incidence[k];
            if (a.x[i] >= a.upper[i]) continue;
            const double t = a.x[i] / (2 * a.p[i]);
            for (int j : paths[i]) {
                int s = a.row[a.index[j]];
                if (s >= 0 && s <= r) h[r*m+s] += t;
            }
        }
        if (!(h[r*m+r] > 0)) return;
        a.diag[r] = 1 / std::sqrt(h[r*m+r]);
    }
    for (int r = 0; r < m; ++r) {
        d[r] *= a.diag[r];
        for (int s = 0; s <= r; ++s) {
            double v = r == s ? 1 + 1e-11 : h[r*m+s] * a.diag[r] * a.diag[s];
            for (int k = 0; k < s; ++k) v -= h[r*m+k] * h[s*m+k];
            if (r == s) {
                if (!(v > 0)) return;
                h[r*m+r] = std::sqrt(v);
                d[r] /= h[r*m+r];
            } else {
                h[r*m+s] = v / h[s*m+s];
                d[r] -= h[r*m+s] * d[s];
            }
        }
    }
    for (int r = m-1; r >= 0; --r) {
        for (int s = r+1; s < m; ++s) d[r] -= h[s*m+r] * d[s];
        d[r] /= h[r*m+r];
    }
    double alpha = 1, ascent = 0, linear = 0;
    for (int r = 0; r < m; ++r) {
        const Link& e = a.links[a.active[r]];
        d[r] *= a.diag[r];
        if (d[r] < 0) alpha = std::min(alpha, -e.price/d[r]);
        ascent += (e.load - e.cap) * d[r];
        linear += e.cap * d[r];
    }
    if (!(ascent > 0 && alpha > 0)) return;
    for (int ls = 0; ls < 24; ++ls, alpha *= 0.5) {
        double gain = -alpha * linear;
        a.trial.assign(paths.size(), 0);
        for (int r = 0; r < m; ++r) {
            const Link& e = a.links[a.active[r]];
            const double q = std::max(0.0, e.price + alpha * d[r]);
            for (int k = e.begin; k < e.begin + e.count; ++k)
                a.trial[a.incidence[k]] += q;
        }
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const double p = a.trial[i];
            const double x = p > 0 ? std::min(a.upper[i], a.w[i]/std::sqrt(p)) : a.upper[i];
            gain += (p*x - a.p[i]*a.x[i]) + a.w[i]*a.w[i]*(1/x - 1/a.x[i]);
        }
        if (gain >= 1e-4 * alpha * ascent) {
            for (int r = 0; r < m; ++r) {
                Link& e = a.links[a.active[r]];
                e.price = std::max(0.0, e.price + alpha * d[r]);
                if (!ls && alpha < 1 && d[r] < 0 && e.price < -1e-13 * alpha * d[r]) {
                    e.price = 0;
                    dropped = true;
                }
            }
            a.p.swap(a.trial);
            return;
        }
    }
}
} // namespace detail

// Positive demand (remaining MiB), positive capacities (MiB/s), each path
// nonempty and without repeated links. Return (primal - dual) / primal.
inline double solve(const std::vector<std::vector<int>>& paths,
                    const std::vector<double>& demand,
                    const std::vector<double>& caps,
                    std::vector<double>& rates) {
    const int n = static_cast<int>(paths.size());
    if (demand.size() != paths.size()) throw std::invalid_argument("wire199 shape");
    rates.resize(n);
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (n <= 2) {
        if (!n) return 0;
        for (int i = 0; i < n; ++i) {
            rates[i] = inf;
            for (int j : paths[i]) rates[i] = std::min(rates[i], caps.at(j));
            if (!(rates[i] > 0 && rates[i] < inf && demand[i] > 0 && demand[i] < inf))
                throw std::invalid_argument("wire199 positive finite inputs");
        }
        if (n == 1) return 0;
        double shared = inf;
        for (int j : paths[0])
            if (caps[j] < shared && std::find(paths[1].begin(), paths[1].end(), j) != paths[1].end())
                shared = caps[j];
        if (shared >= rates[0] + rates[1]) return 0;
        const double u = std::sqrt(demand[0]), v = std::sqrt(demand[1]);
        const double x = shared * (u/(u+v)), y = shared * (v/(u+v));
        if (x > rates[0]) rates[1] = std::min(rates[1], shared - rates[0]);
        else if (y > rates[1]) rates[0] = std::min(rates[0], shared - rates[1]);
        else { rates[0] = x; rates[1] = y; }
        return 8 * std::numeric_limits<double>::epsilon();
    }
    thread_local detail::Workspace a;
    a.links.clear();
    a.order.clear();
    a.index.resize(caps.size(), -1);
    a.w.resize(n);
    a.upper.assign(n, inf);
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (paths[i].empty() || !(demand[i] > 0 && demand[i] < inf))
            throw std::invalid_argument("wire199 positive finite demand and nonempty paths");
        a.w[i] = std::sqrt(demand[i]);
        for (int j : paths[i]) {
            if (static_cast<std::size_t>(j) >= caps.size() || !(caps[j] > 0 && caps[j] < inf))
                throw std::invalid_argument("wire199 invalid link");
            int& t = a.index[j];
            if (t < 0 || t >= static_cast<int>(a.links.size()) || a.links[t].id != j) {
                t = static_cast<int>(a.links.size());
                a.links.emplace_back(j, caps[j]);
            }
            auto& e = a.links[t];
            ++e.count;
            e.sum += a.w[i];
            a.upper[i] = std::min(a.upper[i], caps[j]);
            ++count;
        }
    }
    int offset = 0;
    for (auto& e : a.links) { offset += e.count; e.begin = offset; }
    a.incidence.resize(count);
    for (int i = n-1; i >= 0; --i) for (int j : paths[i]) {
        auto& e = a.links[a.index[j]];
        a.incidence[--e.begin] = i;
        e.load += a.upper[i];
    }
    for (int j = 0; j < static_cast<int>(a.links.size()); ++j)
        if (a.links[j].load > a.links[j].cap) a.order.push_back(j);
    if (a.order.empty()) { rates = a.upper; return 0; }
    std::sort(a.order.begin(), a.order.end(), [&](int j, int k) {
        return a.links[j].sum * a.links[k].cap > a.links[k].sum * a.links[j].cap;
    });
    a.p.assign(n, 0);
    a.x.resize(n);
    a.base.resize(n);
    double best = inf;
    bool dropped = false;
    // Preserve the original search up to its stopping point. When a rare
    // near-degenerate active set misses the registered 1e-7 certificate,
    // continue improving the same dual instead of accepting a loose bound.
    for (int iter = 0; iter < 32768; ++iter) {
        // Re-solve on the reduced active set before allowing a just-dropped
        // row to acquire another tiny price and limit every Newton step.
        if (!dropped) for (int j : a.order) detail::coordinate(a, a.links[j], paths);
        dropped = false;
        // Reassemble actual path prices to certify the dual independently
        // of incremental price arithmetic. Upper bounds are implied by paths.
        a.scale.assign(n, 1);
        for (int i = 0; i < n; ++i) {
            double p = 0;
            for (int j : paths[i]) p += a.links[a.index[j]].price;
            a.p[i] = p;
            a.x[i] = p > 0 ? std::min(a.upper[i], a.w[i] / std::sqrt(p)) : a.upper[i];
        }
        double dual_slack = 0;
        for (int j : a.order) {
            auto& e = a.links[j];
            e.load = 0;
            for (int k = e.begin; k < e.begin + e.count; ++k)
                e.load += a.x[a.incidence[k]];
            dual_slack += e.price * (e.cap - e.load);
            if (e.load > e.cap) {
                const double f = e.cap / e.load;
                for (int k = e.begin; k < e.begin + e.count; ++k) {
                    double& s = a.scale[a.incidence[k]];
                    s = std::min(s, f);
                }
            }
        }
        // L(lambda) = sum_i min_{0<x<=upper_i}(d_i/x+p_i*x) - lambda.cap.
        // Project down only for the primal certificate. No link can overload.
        double primal = 0, residual = dual_slack;
        for (int i = 0; i < n; ++i) {
            const double term = demand[i] / (a.x[i] * a.scale[i]);
            primal += term;
            residual += term * (1 - a.scale[i]);
        }
        const double gap = std::max(0.0, residual / primal)
                         + (n + 16) * std::numeric_limits<double>::epsilon();
        if (gap < best) {
            best = gap;
            for (int i = 0; i < n; ++i) rates[i] = a.x[i] * a.scale[i];
        }
        if (best <= 1e-10 || (iter >= 191 && best <= 1e-7)) break;
        if (iter >= 1) detail::accelerate(a, paths, dropped);
    }
    return best;
}
} // namespace net199
