#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace e192 {

// A separate, constant-rate image ingress per host. Installations are made
// only at frame boundaries. Every pull must finish within one 900 s frame.
// Each stage has a distinct immutable image. Cache hits need no transfer.
class Activation {
    int m_, n_;
    std::vector<int> disk_;                // Image and host sizes, MiB.
    std::vector<double> blobs_, speed_;    // Mbit and Mbit/s, respectively.
    std::vector<double> touched_;
    double last_ = 0;
    static constexpr double absent = std::numeric_limits<double>::infinity();

public:
    std::vector<double> ready;             // Absolute time, +inf if absent.
    std::vector<std::uint8_t> cached;       // Includes reserved pulls.
    double mbit = 0;
    int pulls = 0;

    Activation(int m, int n, const int* disk, const double* blobs, const double* speed)
        : m_(m), n_(n) {
        if (m <= 0 || n <= 0 || m > std::numeric_limits<int>::max() / n ||
            m > std::numeric_limits<int>::max() - n || !disk || !blobs || !speed)
            throw std::invalid_argument("invalid image layout");
        for (int i = 0; i < m; ++i)
            if (disk[i] <= 0 || !std::isfinite(blobs[i]) || blobs[i] < 0)
                throw std::invalid_argument("invalid image footprint or transfer size");
        for (int j = 0; j < n; ++j)
            if (disk[m+j] < 0 || !std::isfinite(speed[j]) || speed[j] <= 0)
                throw std::invalid_argument("invalid host storage or image ingress");
        disk_.assign(disk, disk+m+n);
        blobs_.assign(blobs, blobs+m);
        speed_.assign(speed, speed+n);
        ready.assign(m*n, absent);
        cached.resize(m*n);
        touched_.resize(m*n);
    }

    void install(double t, const std::uint8_t* x, const int* refs) {
        if (!std::isfinite(t) || t < last_ || !x || !refs)
            throw std::invalid_argument("invalid image install time or input");
        // Validate the complete request before changing any host. Storage is
        // reserved once for the union, regardless of the number of references.
        for (int j = 0; j < n_; ++j) {
            std::int64_t used = 0;
            long double incoming = 0;
            for (int i = 0; i < m_; ++i) {
                const int h = i*n_+j;
                if (x[h] > 1 || refs[h] < 0 || (refs[h] && !cached[h]))
                    throw std::invalid_argument("invalid deployment or missing pinned image");
                if (cached[h] && ready[h] > t)
                    throw std::logic_error("previous image pulls have not finished");
                if (x[h] || refs[h]) used += disk_[i];
                if (x[h] && !cached[h]) incoming += blobs_[i];
            }
            if (used > disk_[m_+j])
                throw std::invalid_argument("deployed and pinned images exceed storage");
            if (incoming / speed_[j] >= 900)
                throw std::invalid_argument("image transfer duration must be below one frame");
        }

        std::vector<int> idle, missing;
        idle.reserve(m_);
        missing.reserve(m_);
        last_ = t;
        mbit = 0;
        pulls = 0;
        for (int j = 0; j < n_; ++j) {
            idle.clear();
            missing.clear();
            std::int64_t used = 0;
            for (int i = 0; i < m_; ++i) {
                const int h = i*n_+j;
                if (x[h]) {
                    // LRU by last deployment use. Draining refs protect the
                    // image but polling refs never refreshes an idle entry.
                    touched_[h] = t;
                    if (!cached[h]) {
                        cached[h] = 1;
                        missing.push_back(i);
                        mbit += blobs_[i];
                        pulls += blobs_[i] > 0;
                    }
                } else if (cached[h] && !refs[h]) idle.push_back(h);
                if (cached[h]) used += disk_[i];
            }
            std::sort(idle.begin(), idle.end(), [&](int a, int b) {
                if (touched_[a] != touched_[b]) return touched_[a] < touched_[b];
                return a < b;  // Simultaneous last use, lower stage id first.
            });
            for (int h : idle) {
                if (used <= disk_[m_+j]) break;
                used -= disk_[h/n_];
                cached[h] = 0;
                ready[h] = absent;
            }
            // Equal sharing, all missing images start together. At completion
            // of i each other pull k has received min(B_i,B_k) Mbit.
            for (int i : missing) {
                long double delivered = 0;
                for (int k : missing) delivered += std::min(blobs_[i], blobs_[k]);
                ready[i*n_+j] = static_cast<double>(t + delivered / speed_[j]);
            }
        }
    }
};

}  // namespace e192
