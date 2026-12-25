#pragma once
// Acceptance-only ledger updated at queue membership changes. It cannot
// sample, schedule, allocate work or write the engine's counters.
struct Ledger166 {
    int horizon=168;
    // A secondary audit only. No participation in scheduling or engine time.
    double probe_start=0;
    array<int,136> probe_xor{};
    array<long double,704> probe_solo{},probe_all{};
    struct Timer {
        int active=0;
        double last=0,shared=0,busy=0;
        double overlap(double t) const {return shared+(active>1?t-last:0.);}
        double occupied(double t) const {return busy+(active?t-last:0.);}
        void change(double t,int delta) {
            if(t<last || active+delta<0)throw logic_error("queue counter");
            shared=overlap(t);busy=occupied(t);last=t;active+=delta;
        }
    };
    array<Timer,168> timers{};
    struct Hop {int resource,cell;double start,overlap;};
    unordered_map<RequestId,Hop> wires;
    array<double,704> dispatched{},finished{},radio_in{},radio_out{},wire_time{},wire_shared{};
    array<double,22*104> joined{},planned{};
    array<array<int,256>,24> arrival_bins{};
    array<int,24> tags{};
    int64_t arrivals=0,completed=0,pending=0,background=0,old=0,old_changed=0;
    double last=0,high_since=-1;
    long double area=0,delay=0;
    vector<pair<double,double>> high;
    double high_duration(double t) const {
        double l=t-7200.,sum=0;
        for(const auto& p:high)sum+=max(0.,p.second-max(l,p.first));
        if(high_since>=0)sum+=t-max(l,high_since);
        return sum;
    }
    void residence(double t,int delta) {
        area+=static_cast<long double>(t-last)*pending;
        last=t;pending+=delta;
        if(pending==73350 && delta==1)high_since=t;
        if(pending==73349 && delta==-1){high.emplace_back(high_since,t);high_since=-1;}
    }
    void observe(double t,const Req& q,int r,int delta,const Layout& x,
                 const resource30::Profile& profile){
        const int k=STAGES[START[q.service]+q.stage];
        const int s=k*32+(r>=136?q.access:q.dest);
        const bool scored=q.at<double(horizon)*7200.;
        if(q.frame!=min(uint32_t(q.at/7200.),uint32_t(horizon-1)) ||
           q.frame>=profile.frames.size() || q.state!=1)throw logic_error("arrival frame");
        auto& c=timers[r];
        if(r>=32 && r<136){
            // Exactly one active job => XOR of all cell ids gives its cell.
            if(c.active==1)probe_solo.at(probe_xor[r])+=
                static_cast<long double>(t)-max(probe_start,c.last);
            probe_xor[r]^=s;
            if(delta<0)probe_all[s]+=static_cast<long double>(t)-max(probe_start,wires.at(q.id).start);
        }
        c.change(t,delta);
        if(r>=136){
            if(delta>0){
                ++radio_in[s];
                if(scored){++arrivals;residence(t,1);}else ++background;
                int b=int(q.at/900.);
                if(tags[b%24]!=b+1){arrival_bins[b%24].fill(0);tags[b%24]=b+1;}
                ++arrival_bins[b%24][q.access*8+q.service];
            }else ++radio_out[s];
            return;
        }
        if(delta<0){
            if(r<32){
                ++finished[s];
                if(scored && q.stage+1==LEN[q.service]){
                    ++completed;delay+=t-q.at;residence(t,-1);
                }
            }else{
                auto h=wires.at(q.id);
                if(h.resource!=r || h.cell!=s)throw logic_error("changed hop in transit");
                wire_time[s]+=t-h.start;wire_shared[s]+=c.shared-h.overlap;
                wires.erase(q.id);
            }
            return;
        }
        const int len=ROUTE_L[q.src][q.dest];
        const auto& route=ROUTE[q.src][q.dest];
        if(r==(len?32+route[0]:q.dest)){
            if(!x[k][q.dest])throw logic_error("new dispatch to inactive position");
            ++dispatched[s];
            if(q.frame+1<profile.frames.size()){
                ++old;
                if(profile.frames[q.frame].work[k]!=profile.frames.back().work[k] ||
                   profile.frames[q.frame].input[k]!=profile.frames.back().input[k])++old_changed;
            }
            for(int j=0;j<len;j++)++planned[k*104+route[j]];
        }
        if(r>=32){
            ++joined[k*104+r-32];
            if(!wires.emplace(q.id,Hop{r,s,t,c.shared}).second)throw logic_error("duplicate wire");
        }
    }
};
