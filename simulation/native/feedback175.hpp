// Included in Engine. Passive measurements are reset on each scored boundary.
// A checkpoint only needs the live physical jobs and request frames.
struct Feedback175 {
    struct Row {
        double weight=0, since=0, served=0;
        double since_column[2]{}, shared[2]{};
        int count=0;
    };
    struct Meter {
        // The global virtual clock advances by dt / sum(weights).
        // A sampled column's clock advances by its own fraction of service.
        // Only the arriving/departing stage has to settle its row.
        double last=0, clock=0, paid[2]{}, bins[8]{};
        int column[2]{};
        Row rows[STAGE_COUNT]{};
        void advance(double elapsed,size_t count,double total){
            const double t=last;
            last=elapsed;
            if(!count || t==elapsed)return;
            if(!(elapsed>t && elapsed<=7200. && total>0))
                throw logic_error("invalid physical feedback interval");
            const double du=(elapsed-t)/total;
            clock+=du;
            for(int c=0;c<2;++c)paid[c]+=rows[column[c]].weight*du;
            double begin=t;
            for(int b=int(t/900.);begin<elapsed;++b){
                const double end=min(elapsed,900.*(b+1));
                bins[b]+=(end-begin)*count;
                begin=end;
            }
        }
        void change(int stage,int delta,double weight){
            auto& row=rows[stage];
            row.served+=row.weight*(clock-row.since);
            row.since=clock;
            for(int c=0;c<2;++c){
                row.shared[c]+=row.count*(paid[c]-row.since_column[c]);
                row.since_column[c]=paid[c];
            }
            row.count+=delta;
            row.weight=row.count ? row.weight+weight : 0.;
        }
    };
    bool enabled=false;
    uint64_t stream=0;
    vector<Meter> meters;
    vector<double> od;
    array<double,STAGE_COUNT*32> completions{};
    array<double,STAGE_COUNT*136+32> boundary{};
    vector<array<double,69>> samples;

    // Independent counter-based samples. Paired executions use identical
    // resource columns and the same request/stage keys, regardless of order.
    static uint64_t mix(uint64_t x){
        x+=0x9e3779b97f4a7c15ULL;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x=(x^(x>>27))*0x94d049bb133111ebULL;
        return x^(x>>31);
    }
    int read(double* out,size_t len) const {
        if(enabled || meters.size()!=136 ||
           len!=od.size()+completions.size()+136*(STAGE_COUNT*3+2+8)
                 +boundary.size()+69*samples.size())return -1;
        out=copy(od.begin(),od.end(),out);
        out=copy(completions.begin(),completions.end(),out);
        for(int i=0;i<STAGE_COUNT;++i)
            for(const auto& m:meters)*out++=m.rows[i].served;
        for(const auto& m:meters)for(int i=0;i<STAGE_COUNT;++i){
            const auto& row=m.rows[i];
            for(int c=0;c<2;++c){
                // Integral of (N_i - 1[i=j]) * p_j. Remove work done
                // by each job on itself for a diagonal column.
                const double d=row.shared[c]-(i==m.column[c]?row.served:0.);
                if(d < -1.e-6)throw logic_error("negative competition integral");
                *out++=max(0.,d);
            }
        }
        for(const auto& m:meters)for(int c:m.column)*out++=c;
        for(int b=0;b<8;++b)for(const auto& m:meters)*out++=m.bins[b];
        out=copy(boundary.begin(),boundary.end(),out);
        for(const auto& s:samples)out=copy(s.begin(),s.end(),out);
        return 0;
    }
} f175;

void change175(int idx,RequestId rid,int delta,double weight){
    const auto& q=R(rid);
    f175.meters[idx].change(STAGES[START[q.service]+q.stage],delta,weight);
}
void start175(uint64_t seed,int64_t start){
    auto& f=f175;
    f.enabled=true;
    f.stream=Feedback175::mix(seed^Feedback175::mix(uint64_t(start)));
    f.od.assign(STAGE_COUNT*32*32,0.);
    f.completions.fill(0.);
    f.samples.clear();
    f.meters.assign(136,{});
    for(int r=0;r<136;++r){
        auto& m=f.meters[r];
        const auto sample=Feedback175::mix(f.stream ^ uint64_t(0x17500000+r));
        m.column[0]=int(sample%STAGE_COUNT);
        m.column[1]=int(sample/STAGE_COUNT%(STAGE_COUNT-1));
        if(m.column[1]>=m.column[0])++m.column[1];
        for(const auto& j:resources[r].jobs)change175(r,j.owner,1,j.weight);
    }
}
void finish175(){
    for(int r=0;r<136;++r){
        auto& m=f175.meters[r];
        m.advance(now-period_start174,resources[r].jobs.size(),resources[r].sum.weights);
        for(int i=0;i<STAGE_COUNT;++i)m.change(i,0,0.);
    }
    f175.boundary=dwell174;
    f175.enabled=false;
}
void dispatch175(const Req& q,int stage){
    ++f175.od[(stage*32+q.src)*32+q.dest];
    const auto key=uint64_t(q.id)*32+uint64_t(stage);
    if(Feedback175::mix(f175.stream ^ key ^ 0x1751751751751751ULL)&1023)return;
    auto& row=f175.samples.emplace_back();
    row.fill(0.);
    row[0]=stage;
    row[1]=q.src;
    row[2]=q.dest;
    row[3]=work_for(q,stage);
    row[4]=input_for(q,stage);
    for(int node:deployed174[stage]){
        const auto& cpu=resources[node];
        row[5+node]=cpu.backlog(now-cpu.last)/cpu.cap;
        for(int h=0;h<ROUTE_L[q.src][node];++h)
            row[37+node]+=resources[32+ROUTE[q.src][node][h]].jobs.size();
    }
}
int carry175(double* out,size_t len){
    if(len!=STAGE_COUNT*136*4 || f175.enabled)return -1;
    fill_n(out,len,0.);
    for(int r=0;r<136;++r){
        const auto& res=resources[r];
        for(const auto& j:res.jobs){
            const auto& q=R(j.owner);
            const int i=STAGES[START[q.service]+q.stage];
            double* part=out+i*136*4;
            ++part[r*4];
            part[r*4+1]+=res.left(j,now-res.last)/res.cap;
            if(r<32)continue;
            // A dispatched stage is committed to its destination and all
            // later hops. Work and bytes follow the original request frame.
            ++part[q.dest*4+2];
            part[q.dest*4+3]+=work_for(q,i)/resources[q.dest].cap;
            for(int h=j.hop+1;h<ROUTE_L[q.src][q.dest];++h){
                const int e=32+ROUTE[q.src][q.dest][h];
                ++part[e*4+2];
                part[e*4+3]+=input_for(q,i)/resources[e].cap;
            }
        }
    }
    return 0;
}
