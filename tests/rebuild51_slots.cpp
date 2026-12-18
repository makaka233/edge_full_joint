// Unit checks only. Inject no work into the paired simulator runs.
#define FAST_ENGINE_LIBRARY
#include "../simulation/native/native_exact.cpp"

int main(){
    simulation::Environment env(31000000, 2);
    auto& engine=env.engine;
    Input a{0.1,0,42,0,0}, b{0.2,1,42,0,1};
    if(!engine.on_opportunity(a) || !engine.on_opportunity(b) ||
       a.id==b.id || env.metrics().marks!=2 || env.metrics().peak!=2)return 1;
    engine.activate_compact(a);
    engine.R(a.id).state=1;
    b.id=a.id+(1LL<<24);
    engine.activate_compact(b);
    engine.R(b.id).state=1;
    if(engine.R(a.id).service!=0 || engine.R(b.id).service!=1 ||
       engine.live_slots.size()!=2 || engine.ring_requests.size()!=2)return 2;
    for(int i=0;i<32;++i)for(int j=0;j<32;++j){
        double time=0.;
        for(int k=0;k<ROUTE_L[i][j];++k)time+=1./BANDWIDTH[ROUTE[i][j][k]];
        if(time!=PATH_TIME[i][j])return 3;
    }
}
