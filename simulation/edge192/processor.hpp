#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <vector>

namespace e192 {

struct Done {
    std::uint64_t id;
    double time;       // Absolute completion time in seconds.
    double contested;  // Time with any other job on this resource.
    double cross;      // Subset with another business present.
    double work;       // Original job work, in the numerator units of rate.
    double exclusive;  // Time as the only resident job.
};

// A single work-conserving equal-share resource. The virtual service clock
// grows by rate * dt / residents. A job finishes when the clock reaches its
// insertion reading plus its work. Contention has the same indicator for
// every resident, including cross-business contention iff >=2 types coexist.
// Thus each job needs only its entry readings, even across rate changes.
struct Processor {
    int size() const { return static_cast<int>(q_.size()); }
    double rate() const { return rate_; }
    double remaining() const { return static_cast<double>(std::max(0.L, outstanding_)); }
    double next() const { return due_; }

    void set(double t, double rate) {
        if (!std::isfinite(rate) || rate < 0)
            throw std::invalid_argument("invalid resource rate");
        advance(t);
        if (rate != rate_) {
            rate_ = rate;
            schedule();
        }
    }

    void push(double t, std::uint64_t id, int business, double work) {
        if (!std::isfinite(work) || work < 0)
            throw std::invalid_argument("invalid job work");
        advance(t);
        q_.push({service_ + work, id, business, work, clocks_});
        if (++count(business) == 1) ++types_;
        outstanding_ += work;
        schedule();
    }

    Done pop() {
        if (!std::isfinite(due_))
            throw std::logic_error("no finite resource completion");
        advance(due_);
        const Job j = q_.top();
        q_.pop();
        if (--count(j.business) == 0) {
            --types_;
            if (!common(j.business)) extra_.erase(j.business);
        }
        Done result{j.id, now_, double(clocks_.contested - j.entry.contested),
                    double(clocks_.cross - j.entry.cross), j.work,
                    double(clocks_.exclusive - j.entry.exclusive)};
        if (q_.empty()) {
            // Reset local origins. Idle hours must not cost precision.
            clocks_ = {};
            service_ = outstanding_ = time_low_ = 0;
        } else if (q_.size() == 1) {
            outstanding_ = q_.top().target - service_;
        }
        schedule();
        return result;
    }

    // Endpoints may coincide. At a completion the service clock is pinned to
    // the exact heap key. Other jobs due at the same instant stay due even if
    // the external rate is changed to zero before the caller pops them.
    void advance(double t) {
        if (!std::isfinite(t) || t < now_ || t > due_)
            throw std::logic_error("resource clock went back or skipped a completion");
        if (q_.empty()) {
            now_ = t;
            return;
        }
        long double dt;
        if (t == due_) {
            const long double per_job = q_.top().target - service_;
            dt = per_job == 0 ? 0 : (per_job * q_.size()) / rate_;
            time_low_ += dt - (static_cast<long double>(t) - now_);
            outstanding_ -= per_job * q_.size();
            service_ = q_.top().target;
        } else {
            if (t == now_) return;
            dt = (static_cast<long double>(t) - now_) - time_low_;
            time_low_ = 0;
            const long double delivered = rate_ * dt;
            service_ = std::min(q_.top().target, service_ + delivered / q_.size());
            outstanding_ -= delivered;
            // An observation alone does not reschedule an already published event.
        }
        if (q_.size() == 1) clocks_.exclusive += dt;
        else clocks_.contested += dt;
        if (types_ > 1) clocks_.cross += dt;
        now_ = t;
    }

private:
    struct Clocks {
        long double contested = 0, cross = 0, exclusive = 0;
    };
    struct Job {
        long double target;
        std::uint64_t id;
        int business;
        double work;
        Clocks entry;
        bool operator<(const Job& other) const {
            if (target != other.target) return target > other.target;
            return id > other.id;
        }
    };

    static constexpr double never = std::numeric_limits<double>::infinity();
    std::priority_queue<Job> q_;
    std::array<int, 8> counts_{};
    std::map<int, int> extra_;
    int types_ = 0;
    double now_ = 0, due_ = never, rate_ = 0;
    long double service_ = 0, outstanding_ = 0;
    // Carry sub-ULP seconds across completions within a busy interval.
    long double time_low_ = 0;
    Clocks clocks_;

    bool common(int b) const { return static_cast<unsigned>(b) < counts_.size(); }
    int& count(int b) { return common(b) ? counts_[b] : extra_[b]; }

    void schedule() {
        if (q_.empty()) {
            due_ = never;
            return;
        }
        const long double per_job = q_.top().target - service_;
        if (per_job == 0) due_ = now_;
        else if (rate_ == 0) due_ = never;
        else {
            const long double dt = per_job * q_.size() / rate_;
            due_ = std::max(now_, static_cast<double>(now_ + (dt + time_low_)));
        }
    }
};

}  // namespace e192
