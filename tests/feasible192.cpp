// Build from the repository root with C++17. The independent oracle
// enumerates whole matrices and computes their downward closure.
#include "../simulation/edge192/feasible.hpp"
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
using e192::Feasible;
using std::uint8_t;
using std::vector;

struct World {
    int m, n;
    vector<int> r, d, R, D;
    vector<uint8_t> pin;

    World(int stages, int nodes) : m(stages), n(nodes),
        r(m), d(m), R(n), D(n), pin(m * n) {}

    Feasible start(bool pins = true) const {
        return {m, n, r.data(), d.data(), R.data(), D.data(), pins ? pin.data() : nullptr};
    }

    // Direct capacity and coverage checks without prefix state.
    bool fits(const vector<uint8_t>& x) const {
        for (int v = 0; v < n; ++v) {
            std::int64_t ram = 0, disk = 0;
            for (int s = 0; s < m; ++s) {
                if (x[s * n + v] || pin[s * n + v]) {
                    ram += r[s];
                    disk += d[s];
                }
            }
            if (ram > R[v] || disk > D[v]) return false;
        }
        return true;
    }
    bool covers(const vector<uint8_t>& x) const {
        for (int s = 0; s < m; ++s) {
            int copies = 0;
            for (int v = 0; v < n; ++v) copies += x[s * n + v];
            if (copies == 0) return false;
        }
        return true;
    }
};

void check(bool ok, const char* label, int i = -1, int j = -1) {
    if (!ok) {
        std::fprintf(stderr, "FAILED %s %d %d\n", label, i, j);
        std::exit(1);
    }
}

struct Stats {
    long long systems = 0, invalid_pin = 0, impossible = 0, final = 0,
              prefixes = 0, cells = 0, allowed = 0, blocked = 0, early_stop = 0;
    void report(const char* test) const {
        std::printf("%s systems=%lld invalid_pin=%lld no_completion=%lld "
                    "complete_matrices=%lld prefixes=%lld cells=%lld legal=%lld "
                    "locally_fit_but_blocked=%lld optional_stops=%lld\n",
                    test, systems, invalid_pin, impossible, final, prefixes, cells,
                    allowed, blocked, early_stop);
    }
};

void oracle(const World& w, Stats& st) {
    ++st.systems;
    const int size = w.m * w.n, end = 1 << size;
    vector<uint8_t> x(size), got(size), repeat(size);
    if (!w.fits(x)) {
        ++st.invalid_pin;
        try {
            (void)w.start();
            check(false, "accepted invalid pin");
        } catch (const std::invalid_argument&) {}
        return;
    }
    const bool pins = std::find(w.pin.begin(), w.pin.end(), 1) != w.pin.end();
    vector<uint8_t> possible(end), full(end), local(end);
    for (int p = 0; p < end; ++p) {
        for (int i = 0; i < size; ++i) x[i] = (p >> i) & 1;
        local[p] = w.fits(x);
        full[p] = possible[p] = local[p] && w.covers(x);
        st.final += full[p];
    }
    // Every subset of any feasible complete X is an extendible prefix.
    for (int i = 0; i < size; ++i)
        for (int p = 0; p < end; ++p) possible[p] |= possible[p | (1 << i)];
    st.impossible += !possible[0];
    for (int p = 0; p < end; ++p) {
        if (!possible[p] && p) continue;
        ++st.prefixes;
        auto f = w.start(pins);
        for (int i = 0; i < size; ++i)
            if ((p >> i) & 1) f.add(i / w.n, i % w.n);
        check(f.covered() == bool(full[p]), "stop", p);
        std::fill(got.begin(), got.end(), 9);
        const int n = f.mask(got.data());
        check(n == f.mask(repeat.data()) && repeat == got, "nonrepeatable", p);
        int expected_n = 0;
        for (int i = 0; i < size; ++i) {
            const int after = p | (1 << i);
            const bool expected = (p != after) && possible[after];
            ++st.cells;
            st.allowed += expected;
            st.blocked += possible[p] && p != after && local[after] && !expected;
            expected_n += expected;
            check(got[i] == int(expected), "mask", p, i);
        }
        check(n == expected_n, "count", p);
        st.early_stop += full[p] && n > 0;
    }
}

void exhaustive() {
    World w(2, 2);
    Stats plain, pinned;
    for (int demands = 0; demands < 16; ++demands) {
        for (int i = 0; i < 2; ++i) {
            w.r[i] = 1 + ((demands >> i) & 1);
            w.d[i] = 1 + ((demands >> (i + 2)) & 1);
        }
        for (int caps = 0; caps < 256; ++caps) {
            for (int i = 0; i < 2; ++i) {
                w.R[i] = (caps >> (2 * i)) & 3;
                w.D[i] = (caps >> (2 * i + 4)) & 3;
            }
            for (int pins = 0; pins < 16; ++pins) {
                for (int i = 0; i < 4; ++i) w.pin[i] = (pins >> i) & 1;
                oracle(w, pins ? pinned : plain);
            }
        }
    }
    plain.report("exhaustive_2x2_plain");
    pinned.report("exhaustive_2x2_pinned");
}

void larger() {
    std::mt19937 rng(192);
    Stats st;
    for (int draw = 0; draw < 500; ++draw) {
        World w(draw < 400 ? 3 : 4, 3);
        for (int s = 0; s < w.m; ++s) {
            w.r[s] = 1 + rng() % 5;
            w.d[s] = 1 + rng() % 5;
        }
        for (int v = 0; v < w.n; ++v) {
            w.R[v] = 2 + rng() % 10;
            w.D[v] = 2 + rng() % 10;
        }
        for (int i = 0; i < w.n * w.m; ++i) {
            if (draw % 2 && rng() % 4 == 0) {
                w.pin[i] = 1;
                if (!w.fits(w.pin)) w.pin[i] = 0;
            }
        }
        oracle(w, st);
    }
    // Two-dimensional fragmentation despite sufficient aggregate capacity.
    World pair(3, 2);
    pair.r = {4, 1, 3}; pair.d = {1, 4, 3};
    pair.R = {5, 4}; pair.D = {5, 4};
    oracle(pair, st);
    pair.r = {INT_MAX, 1, 2}; pair.d = {1, INT_MAX - 2, 2};
    pair.R = {INT_MAX, INT_MAX}; pair.D = pair.R;
    oracle(pair, st);
    st.report("mixed_3x3_4x3_3x2");
    check(st.blocked && st.early_stop && st.impossible, "coverage of hard cases");
}

// Synthetic timing only. Include constructor, all masks, uniform draws,
// add and destruction. Confirm every terminal matrix independently.
void bench(const char* name, bool tight, bool pins) {
    constexpr int m = 22, n = 32, runs = 256;
    using Clock = std::chrono::steady_clock;
    std::mt19937 rng(1920 + tight);
    vector<double> times;
    long long queries = 0, additions = 0, legal = 0;
    double us = 0;
    for (int t = 0; t < runs; ++t) {
        World w(m, n);
        for (int s = 0; s < m; ++s) {
            w.r[s] = 4 + rng() % 7;
            w.d[s] = 4 + rng() % 7;
        }
        for (int v = 0; v < n; ++v) {
            w.R[v] = tight ? w.r[v % m] + rng() % 4 : 30 + rng() % 13;
            w.D[v] = tight ? w.d[v % m] + rng() % 4 : 30 + rng() % 13;
        }
        if (pins) for (int s = 0; s < m; s += 3) w.pin[s * n + s] = 1;
        vector<uint8_t> mask(m * n), x(m * n);
        const auto start = Clock::now();
        {
            auto f = w.start(pins);
            for (;;) {
                const int count = f.mask(mask.data());
                ++queries;
                legal += count;
                if (count == 0) {
                    check(f.covered(), "dead end", t);
                    break;
                }
                int rank = std::uniform_int_distribution<int>(0, count - 1)(rng);
                int i = 0;
                while (i < m * n && (rank -= mask[i]) >= 0) ++i;
                check(i < m * n && !x[i], "draw", t, i);
                x[i] = 1;
                f.add(i / n, i % n);
                ++additions;
            }
        }
        const double dt = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        us += dt;
        times.push_back(dt);
        check(w.covers(x) && w.fits(x), "terminal", t);
    }
    std::sort(times.begin(), times.end());
    std::printf("%s runs=%d queries=%lld additions=%lld legal=%lld "
                "mean_us_per_step=%.3f mean_us_per_run=%.3f "
                "median_us=%.3f p95_us=%.3f max_us=%.3f\n",
                name, runs, queries, additions, legal, us / queries, us / runs,
                times[runs / 2], times[runs * 95 / 100], times.back());
}
} // namespace

int main() {
    exhaustive();
    larger();
    bench("slack", false, false);
    bench("slack_pinned", false, true);
    bench("tight", true, false);
    bench("tight_pinned", true, true);
    std::puts("PASS");
}
