// Synthetic residence accounting, with no simulator rollout or policy draw.
#include "../simulation/native/native_api.cpp"

int main() {
    using namespace simulation;
    History h;
    Req r;
    r.access=3;
    r.service=6;
    r.dest=19;
    r.state=1;
    r.at=7199.75;
    h.start_bin(7);
    h.close_bin({r});
    h.start_bin(8);
    h.close_bin({r});
    h.start_bin(9);
    h.account(r,8100.5);
    r.state=2;
    h.close_bin({r});
    array<double,demand_size> out{};
    h.write_occupancy(out.data(),10);
    int j=r.access*SERVICE_COUNT+r.service;
    if(out[j]!=.5/900 || out[rates_per_bin+j]!=1 ||
       out[2*rates_per_bin+j]!=.25/900 || out[19*SERVICE_COUNT+r.service]!=0 ||
       !isnan(out[10*rates_per_bin]))return 1;
    for(int k=10;k<=33;++k)h.start_bin(k);
    h.write_occupancy(out.data(),34);
    if(!all_of(out.begin(),out.end(),[](double x){return x==0;}))return 2;
    cout<<"Access, service, 900 s / 7200 s boundaries and history wrap OK\n";
}
