// Check the production dispatcher without introducing any events or arrivals.
#define FAST_ENGINE_LIBRARY
#include "../../simulation/native/native_exact.cpp"

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<size_t N>
void load(double (&values)[N]) {
    for (double& v : values) check(bool(std::cin >> v), "missing table value");
}

int dims;
std::array<float, 32 * 24> features;
std::array<unsigned char, 32> legal;

int observe(int, double now, int, const float* obs, const unsigned char* mask) {
    check(now == 0., "unexpected clock movement");
    std::copy_n(obs, 32 * dims, features.begin());
    std::copy_n(mask, 32, legal.begin());
    return int(std::find(legal.begin(), legal.end(), 1) - legal.begin());
}

int pick(Engine& e, int service, int src, int index = 0) {
    auto& q = e.requests.front();
    q.service = service;
    q.src = src;
    q.stage = index;
    return e.pick(0, STAGES[START[service] + index]);
}

int sweep(Engine& e, int service, int src, int expected) {
    for (auto& row : e.eligible) for (auto& bit : row) {
        int v;
        check(bool(std::cin >> v) && (v == 0 || v == 1), "bad fixture matrix");
        bit = static_cast<unsigned char>(v);
    }
    check(Engine::chain_layout(e.eligible), "fixture is not whole");
    e.rebuild_next();
    int changes = 0;
    for (int j = 0; j < 10; ++j) for (int ap = 0; ap < 32; ++ap) {
        // Before the fix, the first-stage whole score was identical to the
        // split score on the same layout. Toggle without rebuilding the cache.
        e.whole_chain = false;
        int split = pick(e, j, ap);
        e.whole_chain = true;
        int whole = pick(e, j, ap);
        changes += split != whole;
        if (j == service && ap == src) {
            check(split == src && whole == expected, "first decision mismatch");
        }
    }

    const int following = STAGES[START[service] + 1];
    const double idle = e.WORK[following] / e.CPU[src];
    const double queued = 2.0;
    e.inflight_cpu_work[src] = queued;
    e.scheduler_callback = observe;
    for (int width : {16, 24}) {
        dims = width;
        e.callback_24_mode = dims == 24;
        e.whole_chain = false;
        pick(e, service, src);
        const float* f = features.data() + src * dims;
        check(legal[src] && f[13] == 0 && f[14] < idle, "split continuation lost");
        if (dims == 24) check(f[22] < std::log1p(idle), "split queued continuation lost");
        e.whole_chain = true;
        pick(e, service, src);
        check(legal[src] && f[13] == 0 && f[14] == float(idle) && f[15] == 1,
              "whole lookahead not local");
        if (dims == 24) {
            const double local = (queued + e.WORK[following]) / e.CPU[src];
            check(std::abs(f[22] - std::log1p(local)) < 1e-6, "wrong local queued work");
        }
        for (int k = 1; k < LEN[service]; ++k) {
            check(pick(e, service, expected, k) == expected &&
                  std::count(legal.begin(), legal.end(), 1) == 1, "unpinned continuation");
        }
        const float* last = features.data() + expected * dims;
        check(last[13] == 0 && last[14] == 0 && last[15] == 0 &&
              (dims != 24 || last[22] == 0), "terminal stage has a continuation");
    }
    e.scheduler_callback = nullptr;
    e.inflight_cpu_work[src] = 0;
    check(e.now == 0 && e.heap.empty() && !e.stats.events, "test advanced the engine");
    return changes;
}
}

int main() {
    Engine e("A");
    double cpu[32], work[28], input[28], output[28];
    load(cpu); load(work); load(input); load(output);
    e.set_city(cpu, work, input, output);
    e.requests.emplace_back();
    e.requests.front().id = 0;
    int home = sweep(e, 2, 7, 1);
    int office = sweep(e, 4, 12, 24);
    std::cout << "whole_home=" << home << "/320 whole_office=" << office
              << "/320 events=" << e.stats.events << " time=" << e.now << '\n';
    return 0;
}
