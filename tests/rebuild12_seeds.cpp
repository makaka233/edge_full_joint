// Select exogenous strata before executing any placement. No engine or policy.
#include "../simulation/native/demand.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <string>

using namespace demand;

void check(const Dynamics& d, double t) {
    int total=0;
    for (int r=0;r<4;++r) {
        const auto& fields=d.regions[r];
        total+=int(std::round(fields[Users].value(t)));
        const double activity=fields[Activity].value(t);
        assert(activity>=.27-1e-12 && activity<=.33+1e-12);
        double mass=0, variation=0;
        for(int k=0;k<5;++k){
            const double x=fields[Preference+k].value(t);
            assert(x>=-1e-12);
            mass+=x;
            variation+=std::abs(x-preference[r][k]);
        }
        assert(std::abs(mass-1)<1e-10 && variation<=.24+1e-10);
        for(int k=0;k<3;++k){
            const double x=fields[Device+k].value(t);
            assert(x>=device_min[k]-1e-12 && x<=device_max[k]+1e-12);
        }
    }
    assert(total>=2500 && total<=4500);
}

void emit(const std::string& group, uint64_t seed, double first, double video, double traffic) {
    std::cout << group << ',' << seed << ',' << first/hour << ',' << video << ',' << traffic << '\n';
    Dynamics d(seed);
    const double stop=(group=="week" ? 168 : 24)*hour;
    for(double t=0;t<=stop;t+=900){
        while(d.next_event()<=t) d.advance_event();
        check(d,t);
    }
}

int main() {
    std::cout << std::setprecision(17) << "group,seed,first_hour,S6_commercial,S7_traffic\n";
    int ordinary=0,control=0,up6=0,down6=0,up7=0,down7=0;
    for(uint64_t seed=200000;seed<20000000;seed+=16){
        if(ordinary+control+up6+down6+up7+down7==16) break;
        const double first=Random(seed).wait(96*hour);
        if(first>=24*hour && control<4){
            emit("control",seed,first,1,1);
            ++control;
        }
        if(first<4*hour || first>=8*hour) continue;
        Dynamics d(seed);
        while(d.next_event()<first) d.advance_event();
        assert(d.next_event()==first);
        d.advance_event();
        const double v=d.regions[2][Device].target;
        const double t=d.regions[3][Device+1].target;
        // Keep simultaneous large video and traffic changes out of both strata.
        const bool video=v>=1.20 || v<=.80, traffic=t>=1.20 || t<=.80;
        if(video && traffic) continue;
        int& used=video ? (v>1 ? up6 : down6) : traffic ? (t>1 ? up7 : down7) : ordinary;
        if(used>=(video || traffic ? 2 : 4)) continue;
        emit(video ? "S6" : traffic ? "S7" : "ordinary",seed,first,v,t);
        ++used;
    }
    assert(ordinary==4 && control==4 && up6==2 && down6==2 && up7==2 && down7==2);
    for(uint64_t seed : {30000000,30000016})
        emit("week",seed,Random(seed).wait(96*hour),1,1);
}
