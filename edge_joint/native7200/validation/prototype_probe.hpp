// Included after the unchanged eb_run adapter in an isolated prototype DLL.
extern "C" {
FAST_API void pd_pin_chain(int mode) { pd_pin = mode != 0; }

FAST_API int pd_inspect(double *work, double *host_capacity) {
    for (int k=0;k<28;k++) for (int n=0;n<32;n++) {
        *work++ = PD_WORK[k][n];
        *host_capacity++ = PD_CAP[k][n];
    }
    return 896;
}

// One request per service and dedicated host. The CPU and the first wired
// transmission are real events. These isolated probes do not advance a GS.
FAST_API double pd_one(int service,int host,int ap) {
    try {
        Engine e("A");
        unsigned char x[896]={};
        for (int k=0;k<28;k++) x[32*k+host]=1;
        if (fast_set_layout(&e,x)) return -1;
        Input one{0.,0,42,ap,service};
        e.add_batch(&one,1);
        e.advance(1.50001);
        auto& p=e.periods.at(0);
        if(p.arrived!=1 || p.done!=1 || p.timed_out) return -2;
        return p.completed_delay_sum;
    } catch(...) {return -3;}
}

// Stress the deadline path with a mix of compute and in-flight requests.
// No callbacks, model or public state are retained across probes.
FAST_API int pd_expiry(double *report) {
    try {
        Engine e("A");
        unsigned char x[896]={};
        for (int k=0;k<28;k++) x[32*k+4]=1;
        if(fast_set_layout(&e,x)) return -1;
        vector<Input> v;
        for(int i=0;i<1200;i++) v.push_back(Input{0.,i,i,i%32,i%10});
        e.add_batch(v.data(),int(v.size()));
        e.advance(1.50001);
        auto& p=e.periods.at(0);
        report[0]=p.arrived;
        report[1]=p.done;
        report[2]=p.timed_out;
        report[3]=fast_active(&e);
        report[4]=0.;
        for(auto a:e.inflight_cpu_work) report[4]=max(report[4],abs(a));
        return fast_verify(&e,report+5,report+6);
    } catch(...) {return -2;}
}
}
