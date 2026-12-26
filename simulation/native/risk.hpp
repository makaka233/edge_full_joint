#pragma once
#include <deque>

// REBUILD58 only. No request is removed or rescheduled by this observer.
// Between two physical events the number of outstanding scored jobs is constant.
struct RiskClock {
    static constexpr double budget = 4436208000., span = 7200., limit = 3600.;
    static constexpr int64_t threshold = 73350;
    struct Interval { double left, right; };
    struct State {
        double time=0, area=0, correction=0, high=0;
        int64_t pending=0;
        int reason=0;  // bit 0: area, bit 1: rolling high duration
    } state;
    std::deque<Interval> spans;

    // While high, duration grows at unit speed except when an old high
    // interval exits at the other side of the rolling window.
    double first_hit() const {
        double hit=state.time + (limit-state.high);
        for(auto s:spans){
            if(hit<=s.left+span)break;
            hit+=s.right-s.left;
        }
        return hit;
    }

    // Return true if the proposed time is strictly after the stopping instant.
    // Events tied at that instant still follow the engine's original order.
    bool before(double end){
        auto& s=state;
        if(end==s.time)return false;
#ifdef AGENTD173
        // Integrate the outstanding scored requests under the physical clock.
        // Neither backlog nor elapsed time ends an Agent-D trajectory.
        if(end<s.time || s.pending<0)throw std::logic_error("invalid observation clock");
        double add=s.pending*(end-s.time)-s.correction, total=s.area+add;
        s.correction=(total-s.area)-add;
        s.area=total;
        s.time=end;
        return false;
#else
        if(s.reason)return true;
        if(end<s.time || s.pending<0)throw std::logic_error("invalid risk clock");
        double t=end;
        if(s.pending && s.area+s.pending*(end-s.time)>=budget){
            t=std::clamp(s.time+(budget-s.area)/s.pending,s.time,end);
            s.reason=1;
        }
        const bool high=s.pending>=threshold;
        if(high && s.high+(t-s.time)>=limit){
            double hit=first_hit();
            if(hit<=t){
                s.reason=hit<t ? 2 : s.reason|2;
                t=hit;
            }
        }
        double dt=t-s.time;
        double add=s.pending*dt-s.correction, total=s.area+add;
        s.correction=(total-s.area)-add;
        s.area=total;
        if(high && dt>0){
            if(!spans.empty() && spans.back().right==s.time)spans.back().right=t;
            else spans.push_back({s.time,t});
            s.high+=dt;
        }
        while(!spans.empty() && spans.front().left<t-span){
            auto& front=spans.front();
            double cut=std::min(front.right,t-span);
            s.high-=cut-front.left;
            front.left=cut;
            if(front.left==front.right)spans.pop_front();
        }
        if(spans.empty())s.high=0;
        s.time=t;
        return t<end;
#endif
    }
};
