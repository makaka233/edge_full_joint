// REBUILD192. Independent expectation by enumerating APs and replica pairs.
// Run as a C++17 executable with -O3. No inputs or filesystem writes.
#include "../simulation/edge192/flow.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>

namespace {
using std::vector;
constexpr int length[] = {2,3,3,3,3,3,3,2};
struct Network {
    int n;
    vector<int> route, dest, entry;
    vector<double> work, mb, cap, rates;
    Network(int n, std::mt19937& g, bool no_traffic = false)
        : n(n), route(n*n,-1), entry(32), work(22*n), mb(30), cap(n), rates(32*8) {
        std::uniform_real_distribution<double> draw(.1,1.);
        vector<double> dist(n*n,1.e20);
        for (int j = 0; j < n; ++j) {
            cap[j] = 5000*draw(g);
            dist[j*n+j] = 0.;
        }
        // Connected backbone and random chords, asymmetric directed rates.
        auto link = [&](int j, int k) {
            route[j*n+k] = int(dest.size());
            dest.push_back(k);
            cap.push_back(1000*draw(g));
            dist[j*n+k] = 1./cap.back();
        };
        for (int i = 1; i < n; ++i) {
            const int parent = g()%i;
            for (int j = 0; j < i; ++j) if (j == parent || g()%n < 3) {
                link(i,j);
                link(j,i);
            }
        }
        for (int h = 0; h < n; ++h)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    if (dist[i*n+j] > dist[i*n+h]+dist[h*n+j]) {
                        dist[i*n+j] = dist[i*n+h]+dist[h*n+j];
                        route[i*n+j] = route[i*n+h];
                    }
        for (int& u : entry) u = g()%n;
        for (int a = 0; a < 32; ++a) cap.push_back(250*draw(g));
        for (double& w : work) w = 1800*draw(g);
        for (double& bits : mb) bits = 20*draw(g);
        for (double& r : rates) r = (no_traffic || g()%3 == 0) ? 0. : .3*draw(g);
    }

    e192::Flow flow() const {
        return e192::Flow(n,int(dest.size()),route.data(),dest.data(),entry.data(),
                           work.data(),mb.data(),cap.data(),rates.data());
    }

    vector<double> direct(const vector<int>& x) const {
        vector<vector<int>> hosts(22);
        for (int p : x) hosts[p/n].push_back(p%n);
        vector<double> y(n+dest.size());
        auto transmit = [&](int u, int v, double t) {
            while (u != v) {
                const int e = route[u*n+v];
                y[n+e] += t / cap[n+e];
                u = dest[e];
            }
        };
        for (int a = 0; a < 32; ++a) {
            int offset = 0;
            for (int b = 0; b < 8; ++b) {
                const double r = rates[8*a+b];
                for (int s = 0; s < length[b]; ++s) {
                    const int i = offset+s;
                    for (int j : hosts[i]) {
                        const double f = r/hosts[i].size();
                        y[j] += f * work[i*n+j] / cap[j];
                        if (s == 0) transmit(entry[a],j,mb[i]*f);
                        else for (int u : hosts[i-1])
                            transmit(u,j,mb[i]*f/hosts[i-1].size());
                        if (s+1 == length[b]) transmit(j,entry[a],mb[22+b]*f);
                    }
                }
                offset += length[b];
            }
        }
        return y;
    }
};

void require(bool test, const char* msg) {
    if (!test) throw std::runtime_error(msg);
}
double maximum = 0;
int checks = 0;
void same(const vector<double>& got, const vector<double>& expected) {
    require(got.size() == expected.size(), "resource count");
    for (int z = 0; z < int(got.size()); ++z) {
        double err = std::abs(got[z] - expected[z]);
        maximum = std::max(maximum,err);
        require(err < 1.e-12 * (1.+std::abs(expected[z])), "load discrepancy");
    }
}
vector<double> query(const e192::Flow& f, int p, int n) {
    vector<double> out(f.load.size());
    int last = -1;
    f.delta(p/n,p%n,[&](int z, double d) {
        require(z > last && z < int(out.size()), "repeated or invalid callback");
        last = z;
        out[z] = d;
    });
    return out;
}
void check(int n, int count, std::mt19937& g, bool zero = false) {
    Network net(n,g,zero);
    auto f = net.flow();
    vector<int> ids(22*n), prefix;
    std::iota(ids.begin(),ids.end(),0);
    std::shuffle(ids.begin(),ids.end(),g);
    for (int k = 0; k < count; ++k) {
        const auto before = f.load;
        auto direct = net.direct(prefix);
        same(before,direct);
        const auto adding = query(f,ids[k],n);
        // All candidates at every prefix on small systems. Sample the
        // remaining candidates in addition to the actual one on larger ones.
        for (int h = k; h < int(ids.size()); h += n < 10 ? 1 : 11) {
            const int p = ids[h];
            prefix.push_back(p);
            auto ref = net.direct(prefix);
            prefix.pop_back();
            for (int z = 0; z < int(ref.size()); ++z) ref[z] -= direct[z];
            same(query(f,p,n),ref);
            ++checks;
        }
        require(f.load == before && adding == query(f,ids[k],n), "queries mutated state");
        prefix.push_back(ids[k]);
        f.add(ids[k]/n,ids[k]%n);
        for (int z = 0; z < int(direct.size()); ++z) direct[z] += adding[z];
        same(f.load,direct);
    }
    same(f.load,net.direct(prefix));
    auto alt = net.flow();
    for (auto it = prefix.rbegin(); it != prefix.rend(); ++it) alt.add(*it/n,*it%n);
    require(f.load == alt.load, "insertion order changed load");
    for (int h = count; h < int(ids.size()); ++h)
        require(query(f,ids[h],n) == query(alt,ids[h],n), "order changed delta");
}

void bench(std::mt19937& g) {
    constexpr int n = 32, size = 22*n, steps = 80, runs = 41;
    vector<double> times;
    double sum = 0.;
    long long terms = 0;
    int edges = 0;
    for (int t = 0; t < runs; ++t) {
        Network net(n,g);
        edges += int(net.dest.size());
        vector<int> ids(size);
        std::iota(ids.begin(),ids.end(),0);
        std::shuffle(ids.begin(),ids.end(),g);
        auto start = std::chrono::steady_clock::now();
        auto f = net.flow();
        for (int k = 0; k < steps; ++k) {
            // Pad the decreasing number of absent cells to 704 queries.
            for (int j = 0; j < size; ++j) {
                const int p = ids[j < k ? j+k : j];
                f.delta(p/n,p%n,[&](int z, double d) {
                    sum += d * (z+1);
                    ++terms;
                });
            }
            f.add(ids[k]/n,ids[k]%n);
        }
        auto end = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(end-start).count());
        sum += std::accumulate(f.load.begin(),f.load.end(),0.);
    }
    std::sort(times.begin(),times.end());
    std::cout << "bench systems=" << runs << " nodes=" << n << " mean_edges=" << edges/double(runs)
              << " queries=" << steps*size << " adds=" << steps << " avg_callbacks=" << terms/runs
              << " checksum=" << sum << "\n"
              << "ms (construct + all queries + add) min=" << times[0]
              << " median=" << times[runs/2] << " p95=" << times[38]
              << " max=" << times.back() << "\n";
}
} // namespace

int main() {
    std::mt19937 g(192003);
    check(1,22,g);
    check(3,66,g,true);
    check(4,88,g);
    check(7,154,g);
    check(32,96,g);
    check(46,85,g);
    std::cout << std::setprecision(9) << "direct checks=" << checks
              << " max_abs_error=" << maximum << "\n";
    bench(g);
}
