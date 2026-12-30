#include "../simulation/wire199.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>
#include <string>

namespace {
using Numbers = std::vector<double>;
using Routes = std::vector<std::vector<int>>;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void analytic(const Routes& routes, const Numbers& work, const Numbers& caps,
              const Numbers& truth) {
    Numbers x;
    const double gap = net199::solve(routes, work, caps, x);
    check(gap <= 1e-7, "analytical gap");
    for (size_t i = 0; i < truth.size(); ++i)
        check(std::abs(x[i] - truth[i]) < 3e-6 * truth[i], "analytical rates");
}

void sample(int n, int trials, const std::string& kind, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> log_work(std::log(.001), std::log(200000));
    std::uniform_real_distribution<double> log_cap(std::log(10), std::log(1250));
    Numbers x, w(n), caps(300), load(300);
    Routes paths(n);
    double total_ns = 0, worst_gap = 0, peak = 0;
    int misses = 0;
    for (int trial = 0; trial < trials; ++trial) {
        for (double& c : caps) c = std::exp(log_cap(rng));
        for (double& wi : w) wi = std::exp(log_work(rng));
        if (kind == "gateway") {
            std::fill(caps.begin(), caps.end(), 1000);
            caps[0] = 50;
        }
        for (int i = 0; i < n; ++i) {
            auto& path = paths[i];
            path.clear();
            if (kind == "gateway" || kind == "warehouse") path.push_back(0);
            int hops = 2 + rng() % 9;
            while (static_cast<int>(path.size()) < hops) {
                const int k = rng() % (kind == "overlap" ? 14 : 300);
                if (std::find(path.begin(), path.end(), k) == path.end()) path.push_back(k);
            }
        }
        const auto start = Clock::now();
        double gap = net199::solve(paths, w, caps, x);
        total_ns += std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        std::fill(load.begin(), load.end(), 0);
        double sum_w = 0;
        for (int i = 0; i < n; ++i) {
            check(x[i] > 0 && std::isfinite(x[i]), "nonpositive rate");
            for (int k : paths[i]) load[k] += x[i];
            sum_w += std::sqrt(w[i]);
        }
        if (kind == "gateway")
            for (int i = 0; i < n; ++i)
                check(std::abs(x[i] * sum_w / (50 * std::sqrt(w[i])) - 1) < 1e-10, "gateway");
        for (int k = 0; k < 300; ++k)
            peak = std::max(peak, load[k] / caps[k]);
        check(peak < 1 + 1e-12, "overload");
        check(gap >= 0 && std::isfinite(gap), "nonfinite gap");
        worst_gap = std::max(worst_gap, gap);
        if (gap > 1e-7 && ++misses <= 2)
            std::cerr << "failure " << kind << " n=" << n << " trial=" << trial << " gap=" << gap << '\n';
    }
    std::cout << kind << " n=" << n << " cases=" << trials << " seed=" << seed
              << " ns_per_call=" << total_ns/trials << " peak=" << std::setprecision(16) << peak
              << " gap=" << std::setprecision(8) << worst_gap << " misses=" << misses << std::endl;
    check(misses == 0, "gap");
}
}
int main() {
    analytic({{0,1}}, {123}, {500,25}, {25});
    analytic({{0,2},{1,2}}, {1,9}, {30,90,100}, {25,75});
    analytic({{0,2},{1,2}}, {1,9}, {10,100,100}, {10,90});
    analytic({{0,2},{1,2}}, {1,9}, {10,15,100}, {10,15});
    analytic({{0,1},{0,2},{1,2}}, {1,1,1}, {10,10,10}, {5,5,5});
    analytic({{0},{0,1},{1}}, {1,2,1}, {4,4}, {2,2,2});
    analytic({{0,1},{0,1},{0,1,2}}, {1,4,25}, {100,100.0000000001,10}, {30,60,10});
    std::cout << "analytic cases=7 pass" << std::endl;
    // Redundant equal-capacity rows can repeatedly hit the price boundary.
    const Routes near = {
        {4,0,18,17,20,16,9,12,10},
        {14,4,20,19,2,12},
        {20,6,3,7,12,8,18,0},
        {0,12,15,5,6,13,4},
        {8,10,0,6,5,1,16,11,7,20},
        {16,14},
        {7,17,16,6,0,5,13,2,1},
        {5,9,20,4},
        {9,8,10,16,3},
        {3,16,4,10,0,5,19},
        {12,6,20,9,16,0,2},
        {6,2,11,10,9,12}};
    const Numbers mixed = {
        0.09902640922186905,
        0.008587423829776163,
        265.15929190035456,
        33626.07073320159,
        6443.057418298568,
        2.271144650049587,
        959.4840432284714,
        0.5338047524341594,
        2.407016891295293,
        0.003024777426662492,
        0.2787441105313489,
        0.019894496648756088};
    Numbers rates;
    double gap = net199::solve(near, mixed, Numbers(21, 100), rates);
    std::cout << "equal capacity regression gap=" << gap << std::endl;
    check(gap <= 1e-7, "equal capacity near degeneracy");
    sample(2, 30000, "sparse", 199020);
    sample(3, 30000, "sparse", 199030);
    sample(4, 30000, "sparse", 199040);
    sample(4, 30000, "overlap", 199041);
    sample(100, 1000, "gateway", 199101);
    sample(100, 1000, "warehouse", 199102);
    sample(100, 1000, "sparse", 199103);
    sample(100, 1000, "overlap", 199104);
}
