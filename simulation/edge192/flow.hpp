#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace e192 {

// Expected resource demand for independent uniform stage dispatch. The
// stochastic request size multiplier has unit mean. Radio airtime is invariant
// to placement, and is outside the n CPU + e directed wire resources here.
class Flow {
    static constexpr int stages = 22, services = 8, aps = 32;
    static constexpr int first[] = {0,2,5,8,11,14,17,20,22};
    struct Term { int index; double value; };
    struct Row {
        int prev = -1, next = -1;
        double in = 0, out = 0;             // interstage Mbit/s
        std::vector<int> sites;             // canonical node order
        std::vector<Term> from, to;         // remote nodes with Mbit/s
        std::vector<double> owned;          // CPU, ingress, final return only
    };

    int n_, r_;
    std::array<Row, stages> rows_;
    std::vector<int> route_, dest_;
    std::vector<double> cpu_, inv_, base_, scratch_;
    std::vector<std::vector<Term>> changes_;
    std::vector<unsigned char> used_;

    void transfer(double* dst, int u, int v, double bits) const {
        while (u != v) {
            const int e = route_[u*n_ + v];
            dst[n_ + e] += bits;
            u = dest_[e];
        }
    }

    // If this stage were served only at j, charge its full CPU work and
    // both transfers. An uncovered neighbouring stage has no endpoints.
    void single(int i, int j, double* own, double* other) const {
        const Row& row = rows_[i];
        own[j] += cpu_[i*n_ + j];
        for (const Term& x : row.from) transfer(own, x.index, j, x.value);
        for (const Term& x : row.to) transfer(other, j, x.index, x.value);
    }

    void endpoints(std::vector<Term>& list, int adjacent, double bits) {
        if (adjacent < 0) return; // Fixed AP distribution already installed.
        list.clear();
        const auto& sites = rows_[adjacent].sites;
        if (sites.empty() || bits == 0) return;
        const double share = bits / sites.size();
        for (int j : sites) list.push_back({j, share});
    }

    void rebuild(int i) {
        Row& row = rows_[i];
        endpoints(row.from, row.prev, row.in);
        endpoints(row.to, row.next, row.out);
        std::fill(row.owned.begin(), row.owned.end(), 0.);
        std::fill(base_.begin(), base_.end(), 0.);
        // A shared link demand is owned by its receiver, but a variation in
        // either endpoint must consider the entire demand on this arc.
        for (int j : row.sites)
            single(i, j, row.owned.data(), row.next < 0 ? row.owned.data() : base_.data());

        const int k = static_cast<int>(row.sites.size());
        const double w = k ? 1. / k : 0.;
        for (int z = 0; z < r_; ++z) {
            base_[z] = -(base_[z] + row.owned[z]) * w;
            row.owned[z] *= w * inv_[z];
        }
        // X is the resource vector touching i. With k copies and a new j,
        // X' = (k X + X_single(j))/(k+1). Cache the resulting sparse
        // differences once per affected row for all subsequent queries.
        const double step = 1. / (k + 1);
        for (int j = 0; j < n_; ++j) {
            const int ij = i*n_ + j;
            if (used_[ij]) continue;
            std::copy(base_.begin(), base_.end(), scratch_.begin());
            single(i, j, scratch_.data(), scratch_.data());
            auto& terms = changes_[ij];
            terms.clear();
            for (int z = 0; z < r_; ++z)
                if (scratch_[z] != 0.)
                    terms.push_back({z, scratch_[z] * step * inv_[z]});
        }
    }

    int candidate(int i, int j) const {
        if (i < 0 || i >= stages || j < 0 || j >= n_ || used_[i*n_ + j])
            throw std::invalid_argument("invalid or repeated Flow candidate");
        return i*n_ + j;
    }

public:
    std::vector<double> load;

    Flow(int n, int e, const int* route, const int* dest, const int* entry,
         const double* work, const double* mb, const double* cap, const double* rates)
        : n_(n), r_(n+e), route_(route, route+n*n), dest_(e), cpu_(stages*n),
          inv_(r_), base_(r_), scratch_(r_), changes_(stages*n), used_(stages*n), load(r_) {
        if (e) std::copy_n(dest, e, dest_.begin());
        for (int z = 0; z < r_; ++z) {
            if (!(cap[z] > 0) || !std::isfinite(cap[z]))
                throw std::invalid_argument("invalid Flow capacity");
            inv_[z] = 1. / cap[z];
        }
        for (int u = 0; u < n; ++u) for (int v = 0; v < n; ++v) {
            int at = u;
            for (int hops = 0; at != v; ++hops) {
                const int link = route_[at*n+v];
                if (hops >= n-1 || link < 0 || link >= e || dest_[link] < 0 || dest_[link] >= n)
                    throw std::invalid_argument("invalid Flow path");
                at = dest_[link];
            }
        }
        for (int b = 0; b < services; ++b) {
            double total = 0.;
            for (int a = 0; a < aps; ++a) {
                const double rate = rates[a*services+b];
                if (entry[a] < 0 || entry[a] >= n || rate < 0 || !std::isfinite(rate))
                    throw std::invalid_argument("invalid Flow AP data");
                if (!rate) continue;
                total += rate;
                rows_[first[b]].from.push_back({entry[a], rate*mb[first[b]]});
                rows_[first[b+1]-1].to.push_back({entry[a], rate*mb[stages+b]});
            }
            for (int i = first[b]; i < first[b+1]; ++i) {
                Row& row = rows_[i];
                if (i > first[b]) { row.prev = i-1; row.in = total*mb[i]; }
                if (i+1 < first[b+1]) { row.next = i+1; row.out = total*mb[i+1]; }
                row.owned.resize(r_);
                for (int j = 0; j < n; ++j) cpu_[i*n+j] = total*work[i*n+j];
                rebuild(i);
            }
        }
    }

    template<class F> void delta(int i, int j, F callback) const {
        for (const Term& x : changes_[candidate(i,j)]) callback(x.index, x.value);
    }

    void add(int i, int j) {
        used_[candidate(i,j)] = 1;
        Row& row = rows_[i];
        row.sites.insert(std::lower_bound(row.sites.begin(), row.sites.end(), j), j);
        rebuild(i);
        if (row.prev >= 0) rebuild(row.prev);
        if (row.next >= 0) rebuild(row.next);
        std::fill(load.begin(), load.end(), 0.);
        for (const Row& x : rows_)
            for (int z = 0; z < r_; ++z) load[z] += x.owned[z];
    }
};

} // namespace e192
