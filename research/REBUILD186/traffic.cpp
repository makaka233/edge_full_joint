// Exogenous telemetry only. No scheduler, deployment, or training state.
#include "../../simulation/edge185/workload.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>

#if !defined(REBUILD29_ACCEPTANCE) || defined(AGENTD183)
#error "Use the same spatial demand and full-rate clock as agentd185."
#endif

namespace {
using Four = std::array<int,4>;
constexpr int period=7200, window=900, bins=period/window;
constexpr uint64_t prime=1099511628211ULL;
void require(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void write(int value) { std::cout<<value; }
template<class T,size_t N> void write(const std::array<T,N>& v) {
    std::cout<<'[';
    for (size_t j=0;j<N;++j) {
        if (j) std::cout<<',';
        write(v[j]);
    }
    std::cout<<']';
}
struct Snapshot {
    Four population{},active{};
    void emit() const {
        std::cout<<"{\"population_by_origin\":";
        write(population);
        std::cout<<",\"active_by_origin\":";
        write(active);
        std::cout<<'}';
    }
};

// Use the public spatial-demand clock with the identical seed, independently
// of the tape. People::sync gives exact instantaneous totals determined only
// by Users, Activity and each region's fixed rounding offset. The identities
// of this counters-only mirror are never queried. All IDs come from the tape.
struct Census {
    demand::transfer::SpatialDemand spatial;
    std::array<demand::People,4> counters;
    std::array<double,4> offset;
    explicit Census(uint64_t seed):spatial(seed),counters{{
        demand::People(0,seed+1),demand::People(1,seed+2),
        demand::People(2,seed+3),demand::People(3,seed+4)}} {
        for (int r=0;r<4;++r) offset[r]=demand::Random(seed+r+1).unit();
    }
    Snapshot at(double t) {
        while (spatial.next_event()<=t) spatial.advance_event();
        Snapshot s;
        for (int r=0;r<4;++r) {
            const auto& curves=spatial.regions[r];
            counters[r].sync(curves,t);
            s.population[r]=counters[r].size();
            s.active[r]=counters[r].active_count();
            const int n=int(std::round(curves[demand::Users].value(t)));
            const int active=int(std::floor(n*curves[demand::Activity].value(t)+offset[r]));
            require(n==s.population[r] && active==s.active[r] && active>=0 && active<=n,
                    "regional population or activity mismatch");
        }
        return s;
    }
};
struct Inventory {
    std::array<std::array<int,3>,32> by_ap{};
    std::array<int,460> ap{},service{};
    Inventory() {
        int id=0;
        for (int j=0;j<32;++j) for (int k=0;k<3;++k) {
            by_ap[j][k]=demand::devices[j/8][j%2][k];
            for (int u=0;u<by_ap[j][k];++u) {
                require(id<460,"equipment overflow");
                ap[id]=j;
                service[id++]=k+5;
            }
        }
        require(id==460,"incomplete equipment catalog");
    }
};
struct Counts {
    int arrived=0,humans=0,devices=0,human_ids=0,device_ids=0;
    Four human_ids_by_origin{};
    std::array<Four,4> human_origin_to_region{};
    std::array<std::array<int,8>,32> ap_service{};
    void add(const edge184::Arrival& a,bool first) {
        ++arrived;
        ++ap_service[a.access][a.service];
        if (a.user<460) {
            ++devices;
            device_ids+=first;
        } else {
            // Human IDs carry a stable origin, even after change181::remap.
            const int home=(a.user-460)%4;
            ++humans;
            ++human_origin_to_region[home][a.access/8];
            human_ids_by_origin[home]+=first;
            human_ids+=first;
        }
    }
    void emit() const {
        std::cout<<",\"arrived\":"<<arrived<<",\"human_requests\":"<<humans
                 <<",\"device_requests\":"<<devices<<",\"human_requester_ids\":"<<human_ids
                 <<",\"device_requester_ids\":"<<device_ids<<",\"human_requester_ids_by_origin\":";
        write(human_ids_by_origin);
        std::cout<<",\"human_requests_origin_to_region\":";
        write(human_origin_to_region);
        std::cout<<",\"ap_service\":";
        write(ap_service);
    }
};

void run(uint64_t seed,int periods,const double* table) {
    auto tape=std::make_unique<edge185::Workload>(seed,table,8);
    Census census(seed);
    const Inventory inventory;
    auto begin=census.at(0.);
    std::vector<int> last_window;
    uint64_t fp=14695981039346656037ULL, next_id=0;
    int distinct_humans=0,distinct_devices=0;
    for (int t=0;t<periods;++t) {
        const auto marks=tape->arrivals(t);
        auto p0=begin;
        Counts total;
        size_t j=0;
        std::cout<<"{\"seed\":"<<seed<<",\"mode\":8,\"index\":"<<t<<",\"windows\":[";
        for (int b=0;b<bins;++b) {
            const int slot=bins*t+b;
            const double start=double(slot)*window,end=start+window;
            Counts y;
            while (j<marks->size() && (*marks)[j].time<end) {
                const auto& a=(*marks)[j++];
                require(a.id==next_id++ && a.time>=start && a.user>=0 &&
                        unsigned(a.access)<32 && unsigned(a.service)<8,"invalid external mark");
                if (a.user<460)
                    require(inventory.ap[a.user]==a.access && inventory.service[a.user]==a.service,
                            "device changed service or AP");
                else require(a.service<5,"unexpected human service");
                if (size_t(a.user)>=last_window.size()) last_window.resize(size_t(a.user)+1,-1);
                auto& prior=last_window[a.user];
                if (prior<0) {
                    if (a.user<460) ++distinct_devices;
                    else ++distinct_humans;
                }
                y.add(a,prior!=slot);
                total.add(a,prior<0 || prior/bins!=t);
                prior=slot;
                // Match edge185::World::admit: binary time and remapped mark.
                uint64_t raw;
                std::memcpy(&raw,&a.time,sizeof(raw));
                fp=(fp^raw)*prime;
                fp=(fp^(uint64_t(a.user)*256+a.access*8+a.service))*prime;
            }
            if (b) std::cout<<',';
            std::cout<<"{\"start_s\":"<<start<<",\"end_s\":"<<end<<",\"start\":";
            begin.emit();
            begin=census.at(end);
            std::cout<<",\"end\":";
            begin.emit();
            y.emit();
            std::cout<<'}';
        }
        require(j==marks->size() && size_t(total.arrived)==j,"period count mismatch");
        std::cout<<"],\"start\":";
        p0.emit();
        std::cout<<",\"end\":";
        begin.emit();
        total.emit();
        std::cout<<",\"cumulative_human_requester_ids\":"<<distinct_humans
                 <<",\"cumulative_device_requester_ids\":"<<distinct_devices
                 <<",\"cumulative_arrivals\":"<<next_id<<",\"fingerprint\":"<<fp
                 <<",\"device_inventory_ap_service_5_to_7\":";
        write(inventory.by_ap);
        std::cout<<'}'<<std::endl;
    }
}
} // namespace

int main(int argc,char** argv) {
    try {
        require(argc==4,"traffic SEED PERIODS TABLE");
        const auto seed=std::stoull(argv[1]);
        const int n=std::stoi(argv[2]);
        require(n>0 && n<=168,"expected 1..168 periods");
        std::ifstream file(argv[3]);
        std::array<double,256> table;
        for (auto& x:table) require(bool(file>>x) && std::isfinite(x) && x>0.,"invalid runtime table");
        std::cout<<std::setprecision(17);
        run(seed,n,table.data());
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
