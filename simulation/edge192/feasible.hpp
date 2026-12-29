#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace e192 {

// A prefix can be completed iff one copy of each missing stage can be
// packed in the free capacities. Extra copies can be deleted from any
// completion to obtain such a witness. Previously pinned copies remain
// charged, but may be selected into the new matrix at zero extra cost.
// The witness is never deployed.
struct Feasible {
    Feasible(int m, int n, const int* ram, const int* disk,
             const int* R, const int* D, const std::uint8_t* pinned = nullptr)
            : m_(m), n_(n), missing_(m), unreserved_(m) {
        if (m <= 0 || n <= 0 || m > (std::numeric_limits<int>::max)() / n ||
            !ram || !disk || !R || !D)
            throw std::invalid_argument("invalid deployment dimensions or data");
        need_.resize(m);
        free_.resize(n);
        used_.resize(m * n);
        present_.resize(m);
        pinned_.resize(m * n);
        reserved_.resize(m);
        for (int s = 0; s < m; ++s) {
            if (ram[s] <= 0 || disk[s] <= 0)
                throw std::invalid_argument("nonpositive stage demand");
            need_[s] = {ram[s], disk[s]};
        }
        for (int v = 0; v < n; ++v) {
            if (R[v] < 0 || D[v] < 0)
                throw std::invalid_argument("negative node capacity");
            free_[v] = {R[v], D[v]};
        }
        if (pinned) {
            for (int s = 0; s < m; ++s) {
                for (int v = 0; v < n; ++v) {
                    if (!pinned[s * n + v]) continue;
                    if (!free_[v].fits(need_[s]))
                        throw std::invalid_argument("pinned services exceed capacity");
                    free_[v].take(need_[s]);
                    pinned_[s * n + v] = 1;
                    reserved_[s] = 1;
                }
                unreserved_ -= reserved_[s];
            }
        }
    }

    bool covered() const { return missing_ == 0; }

    // Writes m*n bytes in stage-major order. A stop decision is legal
    // exactly when covered(), including when further copies still fit.
    int mask(std::uint8_t* out) {
        int count = 0;
        bool slack = true;
        for (int s = 0; s < m_; ++s) {
            int places = 0;
            const int row = s * n_;
            for (int v = 0; v < n_; ++v) {
                out[row + v] = !used_[row + v] &&
                               (pinned_[row + v] || free_[v].fits(need_[s]));
                places += out[row + v];
            }
            count += places;
            if (!present_[s] && !reserved_[s] && places <= unreserved_) slack = false;
        }
        // The next action affects just one node. If every missing stage
        // without a pin still has >= unreserved_ choices excluding that
        // node, each can have a distinct node by simple induction.
        if (slack || !count) return count;

        order_.clear();
        for (int s = 0; s < m_; ++s)
            if (!present_[s] && !reserved_[s]) order_.push_back(s);
        work_ = free_;
        if (!pack(unreserved_)) {
            std::fill_n(out, m_ * n_, 0);
            return 0;
        }
        // A copy fitting alongside the witness preserves it. For all
        // other cells, decide existence afresh after that exact choice.
        witness_ = work_;
        for (int s = 0; s < m_; ++s) {
            int left = unreserved_;
            if (!present_[s] && !reserved_[s]) {
                auto it = std::find(order_.begin(), order_.end(), s);
                std::iter_swap(it, order_.end() - 1);
                --left;
            }
            if (!left) continue;
            for (int v = 0; v < n_; ++v) {
                auto& cell = out[s * n_ + v];
                if (!cell || pinned_[s * n_ + v] || witness_[v].fits(need_[s])) continue;
                work_ = free_;
                work_[v].take(need_[s]);
                if (!pack(left)) {
                    cell = 0;
                    --count;
                }
            }
        }
        return count;
    }

    // Precondition: mask()[stage * n + node] == 1 in this prefix.
    void add(int stage, int node) {
        const int i = stage * n_ + node;
        used_[i] = 1;
        if (!pinned_[i]) free_[node].take(need_[stage]);
        if (!present_[stage]) {
            present_[stage] = 1;
            --missing_;
            if (!reserved_[stage]) --unreserved_;
        }
    }

private:
    struct Resources {
        int ram, disk;
        bool fits(Resources q) const { return ram >= q.ram && disk >= q.disk; }
        void take(Resources q) { ram -= q.ram; disk -= q.disk; }
        bool operator==(Resources q) const { return ram == q.ram && disk == q.disk; }
    };
    int m_, n_, missing_, unreserved_;
    std::vector<Resources> need_, free_, work_, witness_;
    std::vector<std::uint8_t> used_, present_, pinned_, reserved_;
    std::vector<int> order_;

    // Search only the first k entries of order_. On failure work_ is
    // unchanged, on success it holds the residuals of one packing.
    bool pack(int k) {
        int chosen = 0, fewest = n_;
        std::int64_t r = 0, d = 0;
        int min_r = need_[order_[0]].ram, min_d = need_[order_[0]].disk;
        for (int i = 0; i < k; ++i) {
            const Resources q = need_[order_[i]];
            r += q.ram;
            d += q.disk;
            min_r = (std::min)(min_r, q.ram);
            min_d = (std::min)(min_d, q.disk);
            int places = 0;
            for (auto b : work_) places += b.fits(q);
            if (!places) return false;
            if (places < fewest) {
                chosen = i;
                fewest = places;
            }
        }
        std::int64_t slots = 0;
        for (auto b : work_) {
            const int n = (std::min)(b.ram / min_r, b.disk / min_d);
            if (!n) continue;
            slots += n;
            r -= b.ram;
            d -= b.disk;
        }
        if (slots < k || r > 0 || d > 0) return false;
        std::swap(order_[chosen], order_[k - 1]);
        const Resources q = need_[order_[k - 1]];
        for (int v = 0; v < n_; ++v) {
            const Resources b = work_[v];
            if (!b.fits(q)) continue;
            // All pending stages are absent everywhere. Equal residual
            // bins are interchangeable for this existence proof only.
            if (std::find(work_.begin(), work_.begin() + v, b) != work_.begin() + v)
                continue;
            work_[v].take(q);
            if (k == 1 || pack(k - 1)) return true;
            work_[v] = b;
        }
        return false;
    }
};

} // namespace e192
