// REBUILD199 audit only. Replay just the exogenous marks for capacity certificates.
#include "edge199.cpp"
// Use the exact tick/arrival stream. No dispatcher, queues or placements are run.
API void arrivals199(void* h,int duration,double* jobs,double* dig){
    auto& a=*static_cast<sim::Sim*>(h);
    int slot=0;
    for(int t=0;t<duration;t+=300){
        a.time=t;
        a.tick();
        while(a.arr<t+300){
            a.time=a.arr;
            a.takeArrival();
            auto& q=a.pool.back();
            const int sec=(int)a.time;
            for(int i=a.off[q.k];i<a.off[q.k+1];++i)
                jobs[sec*22+i]+=q.size*q.eps[i-a.off[q.k]];
            // The next arrival overwrites this scratch request.
            a.pool.clear();a.notes.pop();--a.open;
        }
        if((t+300)%14400==0){
            dig[slot++]=double(a.digest>>32);
            dig[slot++]=double(a.digest&0xffffffff);
        }
    }
}
