// Independent event integration of a host's simultaneous image transfers.
#include "../simulation/edge192/activation.hpp"
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using e192::Activation;
using std::uint8_t;
using std::vector;
constexpr double inf = std::numeric_limits<double>::infinity();

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void rejected(F f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid image event accepted");
}

void hand_cases() {
    // Three pulls on one host, including a simultaneous finish. The other
    // host gets its entire independent bandwidth for its single image.
    int disk[]{1, 2, 3, 6, 2};
    double blobs[]{4, 10, 10}, speeds[]{2, 5};
    Activation a(3, 2, disk, blobs, speeds);
    uint8_t x[]{1,0, 1,1, 1,0};
    int refs[6]{};
    a.install(0, x, refs);
    check(a.ready == vector<double>{6,inf,12,2,12,inf}, "manual completion times");
    check(a.mbit == 34 && a.pulls == 4, "initial transfers");
    rejected([&] { a.install(6, x, refs); });
    refs[2] = 300;  // Do not double-count deployed and pinned storage.
    a.install(900, x, refs);
    check(a.pulls == 0 && a.mbit == 0 && a.ready[2] == 12, "repeat install");
    rejected([&] { a.install(899, x, refs); });

    // An old pinned image is mandatory, even with no new arrivals to it.
    int d[]{1,1,1,2,3};
    double b[]{4,6,7,8}, s[]{1};
    Activation lru(4,1,d,b,s);
    int pins[4]{};
    uint8_t p[]{1,1,0,0}, q[]{0,0,1,0}, r[]{0,0,0,1};
    lru.install(0,p,pins);
    lru.install(900,q,pins);
    check(lru.pulls == 1 && lru.cached == vector<uint8_t>{1,1,1,0}, "retain idle");
    pins[0] = 2;
    pins[1] = 3;
    rejected([&] { lru.install(1800,r,pins); });
    check(lru.pulls == 1 && lru.cached == vector<uint8_t>{1,1,1,0}, "atomic reject");
    pins[1] = 0;
    lru.install(1800,r,pins);
    check(lru.cached == vector<uint8_t>{1,0,0,1} &&
          lru.ready == vector<double>{8,inf,inf,1808}, "pin vs eviction");
    pins[0] = 0;
    lru.install(2700,p,pins);
    check(lru.cached == vector<uint8_t>{1,1,0,0} && lru.pulls == 1 &&
          lru.mbit == 6 && lru.ready[0] == 8, "reuse and repull");
    lru.install(3600,q,pins);
    lru.install(4500,r,pins);
    check(lru.cached == vector<uint8_t>{0,0,1,1}, "LRU, retain newest");
    pins[0] = 1;
    rejected([&] { lru.install(5400,p,pins); });

    // No truncation to the statistical window. Unsupported systems fail.
    int d2[]{1,1,2}, f[2]{};
    double b2[]{450,450};
    uint8_t both[]{1,1};
    Activation slow(2,1,d2,b2,s);
    rejected([&] { slow.install(0,both,f); });
    check(slow.pulls == 0 && slow.cached == vector<uint8_t>{0,0}, "frame reject");
    b2[0] = 0;
    Activation local(2,1,d2,b2,s);
    local.install(900,both,f);
    check(local.pulls == 1 && local.mbit == 450 && local.ready[0] == 900 &&
          local.ready[1] == 1350, "no-transfer local image");
}

struct Audit {
    int pulls = 0, evicted = 0, reused = 0, pins = 0;
    long double max_error = 0;

    // Reintegrate remaining work at each completion, decreasing the number
    // of simultaneous transfers. No closed-form sums of pairwise minima.
    void events(double start, double speed, const vector<int>& stage,
                const vector<double>& blobs, const Activation& world, int j, int n) {
        vector<long double> left;
        for (int i : stage) left.push_back(blobs[i]);
        long double now = start;
        int busy = int(left.size());
        while (busy) {
            long double work = inf;
            for (auto x : left) if (x > 0) work = std::min(work, x);
            now += busy * work / speed;
            for (unsigned k = 0; k < left.size(); ++k) if (left[k] > 0) {
                left[k] -= work;
                if (left[k] == 0) {
                    --busy;
                    const auto err = std::abs(now - world.ready[stage[k]*n+j]);
                    check(err < 1.e-9L, "image completion differs from integration");
                    max_error = std::max(max_error, err);
                }
            }
        }
    }

    void run() {
        constexpr int m = 22, n = 32;
        std::mt19937 rng(192051);
        vector<int> disk(m+n), refs(m*n), last(m*n,-1);
        vector<double> blobs(m), rates(n);
        for (int i = 0; i < m; ++i) {
            disk[i] = 64 + rng()%832;
            blobs[i] = disk[i]*8.388608;
        }
        for (int j = 0; j < n; ++j) {
            disk[m+j] = 1536 + 512*(rng()%6);
            rates[j] = 50 + rng()%151;
        }
        Activation direct(m,n,disk.data(),blobs.data(),rates.data());
        Activation split = direct;
        vector<uint8_t> x(m*n), prev(m*n);
        vector<int> clear(m*n);
        for (int step = 0; step < 336; ++step) {
            const double t = step*7200.;
            auto old = direct.cached;
            auto old_ready = direct.ready;
            // Capacity-feasible per-host subsets. Coverage is tested in the
            // engine. Some old pins drain in the first frame of the step.
            for (int j = 0; j < n; ++j) {
                int free = disk[m+j];
                for (int i = 0; i < m; ++i) {
                    int h = i*n+j;
                    refs[h] = (prev[h] && rng()%4 == 0) ? 1 + rng()%30 : 0;
                    if (refs[h]) free -= disk[i];
                }
                for (int i = 0; i < m; ++i) {
                    int h = i*n+j;
                    x[h] = (refs[h] || free >= disk[i]) && rng()%5 == 0;
                    if (x[h] && !refs[h]) free -= disk[i];
                    if (x[h]) last[h] = step;
                }
            }
            direct.install(t,x.data(),refs.data());
            split.install(t,x.data(),refs.data());
            check(split.pulls == direct.pulls && split.mbit == direct.mbit,
                  "split transfer counters");
            int count = 0;
            long double traffic = 0;
            for (int j = 0; j < n; ++j) {
                vector<int> missing;
                int used = 0, newest_out = -1, oldest_in = step + 1;
                for (int i = 0; i < m; ++i) {
                    int h = i*n+j;
                    if (x[h] || refs[h]) check(direct.cached[h], "lost active image");
                    if (refs[h] && !x[h]) ++pins;
                    if (direct.cached[h]) {
                        used += disk[i];
                        if (!x[h] && !refs[h]) oldest_in = std::min(oldest_in, last[h]);
                        if (old[h]) {
                            check(direct.ready[h] == old_ready[h], "changed cached time");
                            if (!prev[h] && x[h]) ++reused;
                        } else {
                            check(x[h], "fetched unrequested image");
                            missing.push_back(i);
                            traffic += blobs[i];
                            ++count;
                        }
                    } else {
                        check(direct.ready[h] == inf, "stale completion time");
                        if (old[h]) {
                            newest_out = std::max(newest_out, last[h]);
                            ++evicted;
                        }
                    }
                }
                check(used <= disk[m+j] && newest_out <= oldest_in, "LRU or capacity");
                events(t, rates[j], missing, blobs, direct, j, n);
            }
            check(count == direct.pulls && std::abs(direct.mbit - traffic) < 1.e-8,
                  "transfer accounting");
            pulls += count;
            for (int f = 1; f < 8; ++f) {
                split.install(t + 900*f,x.data(),clear.data());
                check(split.mbit == 0 && split.pulls == 0 &&
                      split.cached == direct.cached && split.ready == direct.ready,
                      "segmented cache differs");
            }
            prev = x;
        }
        check(evicted && reused && pins && pulls, "missing randomized cases");
    }
};
}  // namespace

int main() try {
    hand_cases();
    Audit a;
    a.run();
    std::cout << std::setprecision(12)
              << "{\"passed\":true,\"seed\":192051,\"steps\":336,\"frames\":2688,"
              << "\"pulls\":" << a.pulls << ",\"evictions\":" << a.evicted
              << ",\"idle_hits\":" << a.reused << ",\"pin_only\":" << a.pins
              << ",\"max_time_error_s\":" << double(a.max_error) << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "activation192 failed: " << e.what() << '\n';
    return 1;
}
