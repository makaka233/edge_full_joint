#pragma once

// Compiled only into the isolated measurement copy of engine.cpp.
// No scheduling actions or changes to a Processor are made here.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace e192 {
struct SScore {
    static constexpr int WIDTH=64, META=16, TRACE=16;
    struct Candidate {
        double x[6], h[8], score, mass;
    };
    std::vector<Candidate> bank;
    std::vector<double> trace;
    std::array<double,WIDTH> prefix{}, integral{};
    double cutoff=0, previous=0, logp=0, norm_error=0;
    double max_gap=0, min_lp=0;
    std::uint64_t events=0, free=0, scored=0, drained=0, drain_free=0;
    std::uint64_t out_of_range=0, max_choices=0;
    bool capture=false, closed=false;

    static double noise_span() {
        // uniform() in engine.cpp has 52 random bits and half-bin offsets.
        constexpr double half=0x1p-53;
        return std::log(-std::log(half))-std::log(-std::log(1.-half));
    }
    void begin(double horizon, bool record) {
        if (cutoff || !(horizon>0.) || !std::isfinite(horizon))
            throw std::logic_error("invalid S-score start");
        cutoff=horizon;
        capture=record;
    }
    void prepare(std::size_t n, const double* weights) {
        if (!cutoff || closed || !n || !weights)
            throw std::logic_error("expected live neural S probe");
        if (bank.size()<n) bank.resize(n);
    }
    void observe(int c, const double* features, double score) {
        if (!std::isfinite(score)) throw std::logic_error("nonfinite dispatch logit");
        auto& b=bank[c];
        std::copy_n(features,6,b.x);
        b.score=score;
    }
    void advance(double area) {
        if (!std::isfinite(area) || area+1.e-12*(1.+area)<previous)
            throw std::logic_error("invalid area clock");
        const double delta=area-previous;
        for (int k=0;k<WIDTH;k++) integral[k]+=delta*prefix[k];
        previous=area;
    }
    void record(std::uint64_t key, int stage, int from, double time, double area,
                const std::vector<int>& nodes, int choice, const double* weights) {
        ++events;
        drained+=time>=cutoff;
        const int n=int(nodes.size());
        if (choice<0 || choice>=n) throw std::logic_error("invalid choice");
        if (n==1) {
            // Forced choices have log probability and score zero.
            if (capture) trace.insert(trace.end(),{double(key),double(stage),time,area,1.,
                double(nodes[0]),double(nodes[0]),double(from),0.,0.,0.,0.,0.,0.,0.,0.});
            return;
        }
        ++free;
        drain_free+=time>=cutoff;
        scored+=n;
        max_choices=std::max(max_choices,std::uint64_t(n));
        // Complete the prior area interval before adding the current score.
        advance(area);
        double peak=bank[0].score;
        for (int c=1;c<n;c++) peak=std::max(peak,bank[c].score);
        double total=0.;
        for (int c=0;c<n;c++) {
            auto& b=bank[c];
            const double gap=peak-b.score;
            max_gap=std::max(max_gap,gap);
            out_of_range+=gap>noise_span();
            b.mass=std::exp(-gap);
            total+=b.mass;
        }
        const double z=std::log(total);
        const double lp=(bank[choice].score-peak)-z;
        min_lp=std::min(min_lp,lp);
        logp+=lp;
        double sum=0.;
        for (int c=0;c<n;c++) {
            const auto& b=bank[c];
            const double p=b.mass/total;
            const double d=double(c==choice)-p;
            sum+=p;
            for (int h=0;h<8;h++) {
                const double t=b.h[h];
                const double g=d*weights[8*h+7]*(1.-t*t);
                double* v=prefix.data()+8*h;
                for (int f=0;f<6;f++) v[f]+=g*b.x[f];
                v[6]+=g;
                v[7]+=d*t;
            }
            if (capture) {
                trace.insert(trace.end(),{double(key),double(stage),time,area,double(n),
                    double(nodes[choice]),double(nodes[c]),double(from),b.score,(b.score-peak)-z});
                trace.insert(trace.end(),b.x,b.x+6);
            }
        }
        norm_error=std::max(norm_error,std::abs(sum-1.));
    }
    void close(double area) {
        if (closed) throw std::logic_error("already drained");
        advance(area);
        closed=true;
    }
    void report(double* out, int length) const {
        if (!closed || !out || length!=META+2*WIDTH)
            throw std::logic_error("incorrect score report");
        const double fields[META]={double(events),double(free),double(scored),double(drained),
            double(drain_free),double(max_choices),logp,norm_error,max_gap,min_lp,
            noise_span(),double(out_of_range),previous,double(trace.size()/TRACE),
            double(sizeof(SScore)),double(bank.capacity()*sizeof(Candidate))};
        std::copy_n(fields,META,out);
        std::copy(prefix.begin(),prefix.end(),out+META);
        std::copy(integral.begin(),integral.end(),out+META+WIDTH);
    }
};
} // namespace e192
