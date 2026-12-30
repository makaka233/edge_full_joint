#include "../simulation/edge197/world.hpp"
#include <cassert>
using namespace e197;
int main(){
    std::mt19937_64 gen(197409u);
    auto uniform=[&](){return (double(gen()>>12)+0.5)/4503599627370496.;};
    double worst=0;
    for(int t=0;t<20000;t++){
        int n=1+gen()%60;
        CPU h;
        std::vector<Job> j(n);
        Real p(22);
        for(auto& u:p)u=1.+3.*uniform();
        double cap=1.+16.*uniform(), bus=.25+9.*uniform();
        for(auto& job:j){
            job.i=gen()%3==0?7:gen()%22;
            h.q.push_back(&job);
            h.w.push_back(std::pow(10.,-22.+23.*uniform()));
        }
        h.solve(cap,p,bus);
        // Independent scalar bisection of the two nested water levels.
        auto at=[&](double z,int i){return std::min(p[j[i].i],z*std::sqrt(h.w[i]));};
        auto demands=[&](double z,bool scan){
            double x=0;
            for(int i=0;i<n;i++)if((j[i].i==7)==scan)x+=at(z,i);
            return x;
        };
        auto bound=[&](bool own){
            double l=0,u=1.e13;
            for(int k=0;k<125;k++){
                double m=.5*(l+u),a=demands(m,true);
                if(own?a>bus:std::min(a,bus)+demands(m,false)>cap)u=m;
                else l=m;
            }
            return l;
        };
        double base=bound(false),scan=std::min(base,bound(true));
        for(int i=0;i<n;i++){
            double err=std::abs(h.rate[i]-at(j[i].i==7?scan:base,i));
            worst=std::max(worst,err);
            assert(err<1e-9);
        }
    }
    std::cout<<"20000 CPU allocations matched bisection. Max absolute error "<<worst<<"\n";
}
