// External ledger only. No D/S choices or scoring of actions.
// Use the engine's own arrivals. Drop no requests in the scored panel.
#include "edge205.cpp"
API uint64_t external205(sim::Sim* w,double* arrival,double* work,double* total){
    if(!w||w->frame!=-1||w->frames<48)return 0;
    for(int k=0;k<48;++k){
        w->time=300.*k;
        w->tick();
        while(w->arr<300.*(k+1)){
            w->time=w->arr;
            w->takeArrival();
            auto& q=w->pool[0];
            ++arrival[k*w->BU+q.k];
            int begin=w->off[q.k];
            for(int i=begin;i<w->off[q.k+1];++i)
                work[k*w->ST+i]+=q.size*q.eps[i-begin];
            w->notes.pop();
            w->pool.clear();
            --w->open;
        }
    }
    for(int b=0;b<w->BU;++b)
        for(int k=0;k<sim::NSTAT;++k)
            total[b*sim::NSTAT+k]=w->stats[b][k];
    return w->digest;
}
