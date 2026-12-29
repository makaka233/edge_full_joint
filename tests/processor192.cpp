// Standalone C++17 regression for the equal-share resource, no agent or RNG fixtures.
#include "../simulation/edge192/processor.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using e192::Processor;
using e192::Done;
using std::uint64_t;
constexpr double day28 = 28. * 86400.;
constexpr double inf = std::numeric_limits<double>::infinity();

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class F> void rejected(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid event accepted");
}

void hand_cases() {
    Processor p;
    check(p.size() == 0 && p.remaining() == 0 && p.next() == inf, "idle");
    rejected([&] { p.pop(); });
    p.set(0, 2);
    p.push(0, 1, 4, 10);
    p.push(1, 2, 4, 3);
    p.advance(2);
    check(p.remaining() == 9 && p.next() == 4, "same business share");
    p.push(2, 3, 7, 1);
    p.set(2, 3);
    Done c = p.pop();
    check(c.id == 3 && c.time == 3 && c.cross == 1 && c.contested == 1 &&
          c.work == 1 && c.exclusive == 0 && p.remaining() == 7, "third job");
    p.set(3, 2);
    Done b = p.pop();
    check(b.id == 2 && b.time == 4 && b.cross == 1 && b.contested == 3 &&
          b.exclusive == 0 && p.remaining() == 5, "second job");
    const double due = p.next();
    rejected([&] { p.advance(std::nextafter(due, inf)); });
    rejected([&] { p.advance(3.99); });
    rejected([&] { p.push(4, 2, 1, -1); });
    rejected([&] { p.set(4, -1); });
    rejected([&] { p.set(4, inf); });
    rejected([&] { p.set(std::nan(""), 1); });
    p.advance(4.25);
    check(p.next() == due && p.remaining() == 4.5, "observation changed schedule");
    Done a = p.pop();
    check(a.id == 1 && a.time == 6.5 && a.cross == 1 && a.contested == 3 &&
          a.exclusive == 3.5 && p.remaining() == 0, "first job");

    p.push(100, 4, -7, 2);
    p.push(100, 3, 9, 2);
    p.set(102, 0); // Rate change at a tie cannot swallow the completions.
    p.push(102, 5, 9, 1);
    for (uint64_t id : {3, 4}) {
        auto d = p.pop();
        check(d.id == id && d.time == 102 && d.cross == 2 && d.contested == 2,
              "simultaneous completion");
    }
    check(p.next() == inf && p.remaining() == 1, "paused");
    rejected([&] { p.pop(); });
    p.push(103, 8, 0, 0);
    check(p.pop().time == 103, "zero work");
    p.set(105, 2);
    auto d = p.pop();
    check(d.time == 105.5 && d.exclusive == 3.5 && d.cross == 0, "resumed");
}

// Slow direct integration. Each job has its own remaining work and independent
// time counters. All time arithmetic is relative to the start of the trial.
struct Slow {
    struct Job {
        uint64_t id;
        int business;
        long double start, work, left, overlap = 0, cross = 0, alone = 0;
    };
    std::vector<Job> jobs;
    long double now = 0, rate = 1, supplied = 0, submitted = 0;
    auto first() {
        return std::min_element(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
            return a.left < b.left || (a.left == b.left && a.id < b.id);
        });
    }
    long double due() {
        return jobs.empty() || rate == 0 ? inf : now + jobs.size() * first()->left / rate;
    }
    void advance(long double t) {
        const auto dt = t - now;
        now = t;
        if (jobs.empty()) return;
        supplied += rate * dt;
        for (auto& j : jobs) {
            j.left -= dt * rate / jobs.size();
            if (jobs.size() == 1) j.alone += dt;
            else j.overlap += dt;
            for (const auto& other : jobs) {
                if (other.business != j.business) {
                    j.cross += dt;
                    break;
                }
            }
        }
    }
    long double remaining() const {
        long double work = 0;
        for (const auto& j : jobs) work += j.left;
        return work;
    }
};

struct Audit {
    int jobs = 0, peak = 0;
    long double max_time = 0, max_duration = 0, max_work = 0, max_balance = 0;
    void run(unsigned seed, double base, double mean_gap) {
        Processor p;
        Slow r;
        p.set(base, 1);
        std::mt19937_64 rng(seed);
        auto unit = [&] { return std::generate_canonical<double, 53>(rng); };
        auto verify = [&] {
            check(p.size() == int(r.jobs.size()) && p.rate() == r.rate, "queue state");
            peak = std::max(peak, p.size());
            max_work = std::max(max_work, std::abs(r.remaining() - p.remaining()));
            max_balance = std::max(max_balance,
                std::abs(r.submitted - r.supplied - p.remaining()));
            check(max_work < 1e-10 && max_balance < 1e-10, "work conservation");
            if (r.jobs.empty() || r.rate == 0) check(p.next() == inf, "no completion");
            else {
                max_time = std::max(max_time, std::abs((long double)p.next() - base - r.due()));
                check(max_time < 5e-10, "absolute completion");
            }
        };
        auto finish = [&] {
            const auto t = r.due();
            const auto i = r.first();
            r.advance(t);
            const auto predicted = p.next();
            const Done d = p.pop();
            check(d.id == i->id && d.time == predicted && d.work == i->work, "job mismatch");
            max_duration = std::max({max_duration, std::abs(d.cross - i->cross),
                std::abs(d.contested - i->overlap), std::abs(d.exclusive - i->alone),
                std::abs((long double)d.contested + d.exclusive - (t - i->start))});
            check(max_duration < 1e-10 && d.cross >= 0 && d.cross <= d.contested + 1e-14,
                  "job time decomposition");
            r.jobs.erase(i);
            ++jobs;
            verify();
        };
        double time = base;
        for (unsigned k = 1; k <= 1200; ++k) {
            time += mean_gap * 2 * unit();
            const long double relative = (long double)time - base;
            while (r.due() <= relative) finish();
            const auto predicted = p.next();
            p.advance(time);
            r.advance(relative);
            check(predicted == p.next(), "observation rescheduled event");
            if (k % 5 == 0) {
                double rate = k % 85 == 0 ? 0 : .4 + 1.2 * unit();
                p.set(time, rate);
                r.rate = rate;
            }
            const auto business = int(rng() % 10) - 1;
            const double work = 1e-6 + .016 * unit();
            p.push(time, k, business, work);
            r.jobs.push_back({k, business, relative, work, work});
            r.submitted += work;
            verify();
        }
        p.set(time, 1.25);
        r.rate = 1.25;
        while (!r.jobs.empty()) finish();
        check(p.remaining() == 0 && p.next() == inf, "natural drain");
    }
};

double burst() {
    // A large busy period with ns-scale completion spacing after 28 idle days.
    constexpr int n = 100000;
    Processor p;
    p.set(day28, 1e9);
    long double work = 0;
    auto start = std::chrono::steady_clock::now();
    for (int i = n; i > 0; --i) {
        p.push(day28, i, i % 8, 1. + double(i) / n);
        work += 1. + double(i) / n;
    }
    double last = day28;
    for (int i = 1; i <= n; ++i) {
        auto d = p.pop();
        check(d.id == uint64_t(i) && d.time >= last && d.cross <= d.contested &&
              std::abs(d.contested + d.exclusive - (d.time - day28)) < 5e-10,
              "busy interval ordering");
        last = d.time;
    }
    check(std::abs((long double)last - day28 - work / 1e9L) < 5e-10 && p.remaining() == 0,
          "busy interval drift");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void long_interval() {
    // Keep active jobs through 28 days of hourly rate changes, interleaving
    // short cross-business traffic at calendar boundaries.
    Processor p;
    p.set(0, 1);
    const double big = 4 * day28;
    p.push(0, 0, 0, big);
    long double supplied = 0, short_work = 0, overlap = 0;
    for (int h = 0; h < 28 * 24; ++h) {
        const double t = h * 3600.;
        const double speed = (h & 1) ? 1.5 : 0.5;
        p.set(t, speed);
        const double tiny = 1.01e-6 * speed;
        p.push(t, h+1, 1, tiny);
        auto d = p.pop();
        check(d.id == uint64_t(h+1) && std::abs(d.cross - 2.02e-6) < 2e-12 &&
              d.exclusive == 0 && d.cross == d.contested, "micro job at boundary");
        supplied += 3600. * speed;
        short_work += tiny;
        overlap += 2.02e-6L;
        p.advance(t+3600);
        check(std::abs(p.remaining() - (big + short_work - supplied)) < 3e-9,
              "multiweek balance");
    }
    p.set(day28, 2);
    auto d = p.pop();
    check(d.id == 0 && std::abs(d.time - (day28 + (big + short_work - supplied)/2)) < 3e-9 &&
          std::abs(d.cross - overlap) < 1e-10 && d.contested == d.cross &&
          std::abs(d.time - d.exclusive - d.contested) < 2e-9, "multiweek drain");
}
} // namespace

int main() try {
    hand_cases();
    long_interval();
    Audit a;
    for (unsigned trial = 0; trial < 16; ++trial)
        a.run(192000 + trial, (trial & 1) ? day28 : 0., (trial & 2) ? .004 : .012);
    const auto seconds = burst();
    std::cout << std::setprecision(12)
              << "{\"passed\":true,\"multiweek_hours\":672,\"random_jobs\":" << a.jobs
              << ",\"peak_random_jobs\":" << a.peak << ",\"max_time_s\":" << double(a.max_time)
              << ",\"max_duration_s\":" << double(a.max_duration)
              << ",\"max_remaining_error\":" << double(a.max_work)
              << ",\"max_work_imbalance\":" << double(a.max_balance)
              << ",\"burst_jobs\":100000,\"burst_wall_s\":" << seconds
              << ",\"long_double_bits\":" << std::numeric_limits<long double>::digits << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "processor192 failed: " << e.what() << '\n';
    return 1;
}
