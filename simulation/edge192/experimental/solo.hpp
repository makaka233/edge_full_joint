#pragma once

// Only the independent verification build force-includes this file. The
// default engine and its source fingerprint remain unchanged.
#include "../processor.hpp"

namespace e192 {

class Solo {
    Processor core_;
    bool pending_ = false;
    int business_ = 0;
    std::uint64_t id_ = 0;
    double start_ = 0, work_ = 0, due_ = 0;
    long double duration_ = 0;

    // Replay the first insertion *before* any other mutation. In particular
    // this includes advances, rate changes, or arrivals exactly at due_.
    void materialize() {
        if (!pending_) return;
        core_.push(start_, id_, business_, work_);
        pending_ = false;
    }

public:
    int size() const { return pending_ ? 1 : core_.size(); }
    double rate() const { return core_.rate(); }
    double remaining() const { return pending_ ? work_ : core_.remaining(); }
    double next() const { return pending_ ? due_ : core_.next(); }

    void set(double t, double rate) {
        materialize();
        core_.set(t, rate);
    }
    void advance(double t) {
        materialize();
        core_.advance(t);
    }
    void push(double t, std::uint64_t id, int business, double work) {
        if (!pending_ && !core_.size() && core_.rate() > 0 &&
            work > 0 && std::isfinite(work) && unsigned(business) < 8) {
            core_.advance(t);  // validate and preserve the idle time origin
            // On entering an empty processor, service and time_low are zero.
            // Match Processor::schedule's extended precision and final rounding.
            const long double dt = static_cast<long double>(work) / core_.rate();
            const double end = std::max(t, static_cast<double>(t + (dt + 0.L)));
            if (std::isfinite(end)) {
                start_ = t;
                id_ = id;
                business_ = business;
                work_ = work;
                duration_ = dt;
                due_ = end;
                pending_ = true;
                return;
            }
        }
        materialize();
        core_.push(t, id, business, work);
    }
    Done pop() {
        if (!pending_) return core_.pop();
        // No other event on this resource since insertion. The old processor
        // resets its service and contention clocks on becoming empty.
        core_.advance(due_);
        pending_ = false;
        // due_-start_ can round to zero for a positive sub-ULP duration.
        return {id_, due_, 0., 0., work_, static_cast<double>(duration_)};
    }
};

} // namespace e192

// The original header is protected by pragma once. Apply the substitution
// only in translation units explicitly compiled with -include solo.hpp.
#define Processor Solo
