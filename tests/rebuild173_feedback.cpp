// Regression only. Feed two isolated requests through the actual scheduling,
// transfer and service code. Never used by the policy or training runner.
#define AGENTD173
#define REBUILD25_ACCEPTANCE
#define REBUILD29_ACCEPTANCE
#define REBUILD30_ACCEPTANCE
#define REBUILD47_CAPACITY
#define REBUILD51_OPEN
#define REBUILD58
#define REBUILD60
#define REBUILD61
#define REBUILD110
#define REBUILD111
#define REBUILD120_EXCEPTION
#define REBUILD121_AUDIT
#define REBUILD121_EXACT
#define FAST_ENGINE_LIBRARY
#include "../simulation/native/native_exact.cpp"

static void check173(bool ok) {
    if(!ok)throw runtime_error("Agent-D physical feedback regression failed");
}

int main(){
    RiskClock clock;
    clock.state.pending=2000000;
    check173(!clock.before(7200));
    check173(!clock.state.reason && clock.state.area==14400000000.);

    simulation::Environment env(1730001,1);
    auto& e=env.engine;
    array<double,3296> observed{};
    check173(env.feedback173(observed.data(),observed.size())<0);
    Layout fixture{};
    array<int,STAGE_COUNT> dst{};
    int k=0;
    for(int n=0;n<32 && k<STAGE_COUNT;++n)if(e.profile.ssd[n]>=384){
        dst[k]=n;
        fixture[k++][n]=1;
    }
    check173(k==STAGE_COUNT);
    e.set_layout(fixture);
    const int source=(dst[0]+1)%32;
    const auto& f=e.profile.frames.front();
    array<double,22*104> flow{};
    array<double,136> busy{};
    for(int stage=0;stage<2;++stage){
        const int from=stage?dst[0]:source, to=dst[stage];
        busy[to]+=f.work[stage]/f.cpu[to];
        for(int h=0;h<ROUTE_L[from][to];++h){
            const int link=ROUTE[from][to][h];
            flow[stage*104+link]+=f.input[stage];
            busy[32+link]+=f.input[stage]/BANDWIDTH[link];
        }
    }
    // The second arrival is background traffic with a frozen catalog.
    for(int t=0;t<2;++t){
        Input row{7200.*t+.01,t,0,source,0};
        e.add_batch(&row,1);
        e.advance(row.t+10);
        check173(e.stats.completed==uint64_t(t+1));
        check173(env.report().arrived==1 && env.report().completed==1);
        check173(abs(env.report().area()-e.risk.state.area)<1.e-9);
        check173(e.dispatch173[dst[0]]==t+1 && e.dispatch173[32+dst[1]]==t+1);
        check173(accumulate(e.dispatch173.begin(),e.dispatch173.end(),0.)==2*(t+1));
        for(size_t i=0;i<flow.size();++i)
            check173(abs(e.link_mbit173[i]-(t+1)*flow[i])<1.e-8);
        for(int i=0;i<136;++i)
            check173(abs(e.busy173(i)-(t+1)*busy[i])<1.e-8);
    }
    cout<<"Agent-D clock, dispatch, traffic, busy time and frozen tail OK\n";
}
