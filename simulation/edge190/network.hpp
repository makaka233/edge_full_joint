#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <array>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <vector>
#include <random>
#include <stdexcept>

namespace edge190 {

// Each consecutive pair (2j, 2j+1) represents the two directions of a
// full-duplex circuit. Reserve the same background share in each direction.
// Key by absolute period and circuit so forks, call order and repeated
// calls see the same realization. Only the simulator needs this seed.
inline double available(std::uint64_t seed, int t, int directed_edge, double nominal) {
    if (t < 0 || directed_edge < 0 ||
        !std::isfinite(nominal) || nominal <= 0.)
        throw std::invalid_argument("invalid link reservation arguments");
    const auto key = (std::uint64_t(t) << 32) | std::uint64_t(directed_edge / 2);
    // SplitMix64 finalizer. The three background reservations are 25/15/5%.
    auto z = (seed ^ 0x421d36be015ca9d7ULL) + 0x9e3779b97f4a7c15ULL * (key + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return nominal * (15 + 2 * int(z % 3)) / 20.;
}

template<class L>
void network(L& out, std::uint64_t seed) {
    const int n = out.n;
    if (n < 1) throw std::invalid_argument("nonpositive site count");
    using Point = std::array<double,2>;
    auto unit = [](std::mt19937_64& rng) {
        return double(rng() >> 11) * (1.0 / 9007199254740992.0);
    };
    auto squared = [](const Point& a, const Point& b) {
        const double dx = a[0]-b[0], dy = a[1]-b[1];
        return dx*dx + dy*dy;
    };
    std::mt19937_64 sites(seed ^ 0xaaf4781e1526d4cdULL);
    std::mt19937_64 access(seed ^ 0xd2dc5c1893c56a87ULL);
    std::mt19937_64 extra(seed ^ 0x8436407cc441b981ULL);
    std::mt19937_64 rates(seed ^ 0x4b44705b4f1182abULL);
    out.xy.resize(n);
    for (auto& p : out.xy) p = {unit(sites), unit(sites)};

    // Place eight access points uniformly in each quadrant. A site's
    // catchment may cross a quadrant boundary. No site is forced to host an AP.
    for (int ap = 0; ap < 32; ++ap) {
        const int q = ap / 8;
        const Point p = {0.5 * ((q & 1) + unit(access)),
                         0.5 * ((q >> 1) + unit(access))};
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (squared(p, out.xy[j]) < squared(p, out.xy[best])) best = j;
        out.ingress[ap] = best;
    }

    // Prim's Euclidean spanning tree. Squared distances preserve the order
    // of edges. Store one predecessor per site to avoid duplicate circuits.
    std::vector<int> parent(n, -1);
    std::vector<double> key(n, std::numeric_limits<double>::infinity());
    std::vector<bool> used(n, false);
    key[0] = 0.;
    for (int i = 0; i < n; ++i) {
        int u = -1;
        for (int j = 0; j < n; ++j)
            if (!used[j] && (u < 0 || key[j] < key[u])) u = j;
        used[u] = true;
        for (int v = 0; v < n; ++v) if (!used[v]) {
            const double d2 = squared(out.xy[u], out.xy[v]);
            if (d2 < key[v]) {
                key[v] = d2;
                parent[v] = u;
            }
        }
    }

    // Conditional on the coordinates, non-tree circuits are independent.
    // On an unbounded plane of density n, integrating exp(-d/s) gives
    // 2*pi*n*s^2 = 4 expected neighbours before boundary and tree effects.
    constexpr double pi = 3.14159265358979323846;
    const double scale = std::sqrt(2. / (pi * n));
    out.edge.clear();
    std::vector<std::vector<int>> adjacent(n);
    for (int u = 0; u < n; ++u) for (int v = u+1; v < n; ++v) {
        if (parent[u] != v && parent[v] != u &&
            unit(extra) >= std::exp(-std::sqrt(squared(out.xy[u],out.xy[v])) / scale))
            continue;
        if (out.edge.size() > std::size_t(std::numeric_limits<int>::max() - 2))
            throw std::overflow_error("too many directed circuits");
        const int e = int(out.edge.size());
        adjacent[u].push_back(e);
        adjacent[v].push_back(e+1);
        out.edge.push_back({u, v});
        out.edge.push_back({v, u});
    }
    out.edges = int(out.edge.size());
    out.rate.resize(out.edges);
    constexpr int nominal[] = {1000, 2500, 5000, 10000}; // Mbit/s
    for (int e = 0; e < out.edges; e += 2) {
        // A connection between two aggregating sites is more likely to be
        // provisioned at 5 or 10 Gbit/s. All four tiers retain positive mass.
        const auto& uv = out.edge[e];
        const double d = double(std::min(adjacent[uv[0]].size(), adjacent[uv[1]].size()));
        const int base = unit(rates) < d / (1. + d) ? 2 : 0;
        const int tier = base + int(rates() & 1ULL);
        out.rate[e] = out.rate[e+1] = nominal[tier];
    }

    // Integer reciprocal capacities give exact shortest-path comparisons.
    // Prefer fewer hops in a tie. Each reverse route mirrors its forward path.
    out.path.assign(n, std::vector<std::vector<int>>(n));
    using Item = std::tuple<long long, int, int>;
    for (int src = 0; src < n-1; ++src) {
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
        std::vector<long long> dist(n, std::numeric_limits<long long>::max());
        std::vector<int> hops(n, 0), pred(n, -1);
        dist[src] = 0;
        queue.emplace(0, 0, src);
        while (!queue.empty()) {
            const auto [cost, h, u] = queue.top();
            queue.pop();
            if (cost != dist[u] || h != hops[u]) continue;
            for (int e : adjacent[u]) {
                const int v = out.edge[e][1];
                const auto alt = cost + 10000 / int(out.rate[e]);
                if (alt < dist[v] || (alt == dist[v] && h+1 < hops[v])) {
                    dist[v] = alt;
                    hops[v] = h+1;
                    pred[v] = e;
                    queue.emplace(alt, h+1, v);
                }
            }
        }
        for (int dst = src+1; dst < n; ++dst) {
            auto& forward = out.path[src][dst];
            auto& reverse = out.path[dst][src];
            int at = dst;
            while (at != src) {
                const int e = pred[at];
                if (e < 0) throw std::logic_error("unreachable site");
                forward.push_back(e);
                reverse.push_back(e ^ 1);
                at = out.edge[e][0];
            }
            std::reverse(forward.begin(), forward.end());
        }
    }
}

} // namespace edge190
