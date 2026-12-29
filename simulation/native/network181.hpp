#pragma once
#include "scenario.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

// Value-owned, immutable during a flow. Copying the engine also copies the
// topology. All link IDs retain the original reverse ID e^1. REBUILD182
// assigns symmetric capacity multipliers before shortest-path computation.
struct Network181 {
    std::uint8_t ROUTE_L[32][32]{};
    std::int16_t ROUTE[32][32][32]{};
    double PATH_TIME[32][32]{};
    double BANDWIDTH[104]{};
    int endpoints181[104][2]{};

    Network181() { reset_network181(0, false); }

    void reset_network181(std::uint64_t seed, bool enabled) {
        for (int e=0; e<104; ++e) {
            BANDWIDTH[e]=model::BANDWIDTH[e];
            endpoints181[e][0]=endpoints181[e][1]=-1;
        }
        for (int u=0; u<32; ++u) for (int v=0; v<32; ++v) {
            std::fill_n(ROUTE[u][v],32,std::int16_t(-1));
            ROUTE_L[u][v]=0;
            PATH_TIME[u][v]=0.;
            if (enabled) continue;
            ROUTE_L[u][v]=model::ROUTE_L[u][v];
            std::copy_n(model::ROUTE[u][v],6,ROUTE[u][v]);
            PATH_TIME[u][v]=model::PATH_TIME[u][v];
            if (ROUTE_L[u][v]==1) {
                const int e=ROUTE[u][v][0];
                if (e<0 || e>=104) throw std::logic_error("invalid original link ID");
                endpoints181[e][0]=u;
                endpoints181[e][1]=v;
            }
        }
        if (enabled) {
            std::mt19937_64 rng(seed ^ 0x7b0168c2e9145fabULL);
            build181(rng);
#ifdef AGENTD182
            std::mt19937_64 bandwidth(seed ^ 0x51f629028e342db7ULL);
            for (int e=0; e<104; e+=2) {
                // Uniform 0.9..1.5 in tenths, one static draw per physical link.
                std::uint64_t x;
                do { x=bandwidth(); } while (x<(std::uint64_t(0)-7)%7);
                BANDWIDTH[e]=BANDWIDTH[e+1]=model::BANDWIDTH[e]*(9+x%7)/10.;
            }
#endif
            paths181(rng);
        }
        validate181(enabled);
    }

private:
    // Specify Fisher-Yates and the bounded draw explicitly so the graph is
    // reproducible across standard libraries. No demand or CPU RNG is consumed.
    static void shuffle181(int* values, int count, std::mt19937_64& rng) {
        for (int i=count; i>1; --i) {
            const auto n=std::uint64_t(i);
            const auto threshold=(std::uint64_t(0)-n)%n;
            std::uint64_t x;
            do { x=rng(); } while (x<threshold);
            std::swap(values[i-1],values[x%n]);
        }
    }

    void build181(std::mt19937_64& rng) {
        // Four local rings. Opposite gateways 0 and 4 each join a regional
        // backbone cycle. The other six nodes each have exactly one chord.
        int region[4][8];
        for (int r=0; r<4; ++r) {
            for (int k=0; k<8; ++k) region[r][k]=8*r+k;
            shuffle181(region[r],8,rng);
        }
        int ids[52];
        for (int i=0; i<52; ++i) ids[i]=2*i;
        std::sort(ids,ids+52,[this](int a,int b) {
            return BANDWIDTH[a]==BANDWIDTH[b] ? a<b : BANDWIDTH[a]>BANDWIDTH[b];
        });
        // Reserve the four fastest pairs and next four for the two backbones.
        shuffle181(ids,4,rng);
        shuffle181(ids+4,4,rng);
        shuffle181(ids+8,44,rng);
        int pairs=0;
        auto add=[&](int u,int v) {
            if (pairs>=52) throw std::logic_error("too many physical links");
            const int e=ids[pairs++];
            endpoints181[e][0]=endpoints181[e+1][1]=u;
            endpoints181[e][1]=endpoints181[e+1][0]=v;
        };
        for (int gate : {0,4}) {
            int order[4]={0,1,2,3};
            shuffle181(order,4,rng);
            for (int k=0; k<4; ++k)
                add(region[order[k]][gate],region[order[(k+1)%4]][gate]);
        }
        for (const auto& ring : region) {
            for (int k=0; k<8; ++k) add(ring[k],ring[(k+1)%8]);
            int opposite[3]={5,6,7};
            shuffle181(opposite,3,rng);
            for (int k=0; k<3; ++k) add(ring[k+1],ring[opposite[k]]);
        }
        if (pairs!=52) throw std::logic_error("incomplete physical link inventory");
    }

    void paths181(std::mt19937_64& rng) {
        // Integer Floyd-Warshall costs. Prefer fewer hops, then seeded pivot order.
#ifdef AGENTD182
        // Every speed divides 800 * lcm(9,...,15) Mbit/s exactly.
        constexpr double scale=800.*180180.;
#else
        const double scale=*std::max_element(BANDWIDTH,BANDWIDTH+104);
#endif
        constexpr int inf=1<<28;
        int dist[32][32], hops[32][32], next[32][32], order[32];
        for (int u=0; u<32; ++u) {
            order[u]=u;
            for (int v=0; v<32; ++v) {
                dist[u][v]=hops[u][v]=u==v ? 0 : inf;
                next[u][v]=-1;
            }
        }
        shuffle181(order,32,rng);
        for (int e=0; e<104; ++e) {
            const int u=endpoints181[e][0], v=endpoints181[e][1];
            const double ticks=scale/BANDWIDTH[e];
            if (!(ticks>=1. && ticks<inf/32 && ticks==std::floor(ticks)))
                throw std::logic_error("unsupported transmission rate inventory");
            dist[u][v]=int(ticks);
            hops[u][v]=1;
            next[u][v]=e;
        }
        for (int k : order) for (int u=0; u<32; ++u) for (int v=0; v<32; ++v) {
            const int cost=dist[u][k]+dist[k][v], length=hops[u][k]+hops[k][v];
            if (cost<dist[u][v] || (cost==dist[u][v] && length<hops[u][v])) {
                dist[u][v]=cost;
                hops[u][v]=length;
                next[u][v]=next[u][k];
            }
        }
        for (int u=0; u<32; ++u) for (int v=0; v<32; ++v) {
            if (hops[u][v]>=32) throw std::logic_error("unreachable destination");
            int at=u;
            for (int h=0; h<hops[u][v]; ++h) {
                const int e=next[at][v];
                if (e<0 || e>=104) throw std::logic_error("broken route successor");
                ROUTE[u][v][h]=std::int16_t(e);
                PATH_TIME[u][v]+=1./BANDWIDTH[e];
                at=endpoints181[e][1];
            }
            ROUTE_L[u][v]=std::uint8_t(hops[u][v]);
        }
    }

    void validate181(bool generated) const {
        bool seen[32][32]{};
        int degree[32]{};
        for (int e=0; e<104; ++e) {
            const int u=endpoints181[e][0], v=endpoints181[e][1];
            if (u<0 || u>=32 || v<0 || v>=32 || u==v || seen[u][v] ||
                endpoints181[e^1][0]!=v || endpoints181[e^1][1]!=u ||
                !(BANDWIDTH[e]>0.) || BANDWIDTH[e]!=BANDWIDTH[e^1])
                throw std::logic_error("invalid bidirectional network");
            seen[u][v]=true;
            ++degree[u];
        }
        for (int u=0; u<32; ++u) {
            if (generated && (degree[u]<3 || degree[u]>4))
                throw std::logic_error("invalid regional degree");
            for (int v=0; v<32; ++v) {
                const int length=ROUTE_L[u][v];
                if (length>=32 || (length==0)!=(u==v))
                    throw std::logic_error("invalid path length");
                int at=u;
                bool visited[32]{};
                visited[u]=true;
                double travel=0.;
                for (int h=0; h<length; ++h) {
                    const int e=ROUTE[u][v][h];
                    if (e<0 || e>=104 || endpoints181[e][0]!=at)
                        throw std::logic_error("discontinuous path");
                    at=endpoints181[e][1];
                    if (visited[at]) throw std::logic_error("cyclic path");
                    visited[at]=true;
                    travel+=1./BANDWIDTH[e];
                }
                if (at!=v || std::abs(travel-PATH_TIME[u][v])>1.e-14)
                    throw std::logic_error("inconsistent path cost or destination");
            }
            // The original routes are fixed. Only the generated paths must
            // certify minimum transmission time via all edge inequalities.
            if (generated) for (int e=0; e<104; ++e) {
                const int a=endpoints181[e][0], b=endpoints181[e][1];
                if (PATH_TIME[u][b]>PATH_TIME[u][a]+1./BANDWIDTH[e]+1.e-14)
                    throw std::logic_error("nonminimal transmission time");
            }
        }
    }
};
