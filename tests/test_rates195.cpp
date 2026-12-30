// Independent constructed optima, no simulation traces required.
#include "../simulation/edge195/rates.hpp"
#include <iostream>
using namespace r195;
int main(){
    std::vector<double> r;
    auto check=[&](std::vector<double> expected){
        if (r.size()!=expected.size()) throw std::runtime_error("width");
        for(size_t i=0;i<r.size();i++)
            if(!(std::abs(r[i]-expected[i])<2e-5)) throw std::runtime_error("KKT solution");
    };
    cpu(6.4,{4,1,9},{6,6,6},r);
    check({6.4/3,6.4/6,3.2});
    cpu(6,{100,1,9},{2,5,5},r);
    check({2,1,3});
    cpu(6.4,{1,1},{1,2},r);
    check({1,2});
    // Positive dual prices (1,4). w_i = r_i^2 * path_price_i.
    double gap=allocate({5,7},{{0},{0,1},{1}},{4,45,64},r);
    check({2,3,4});
    gap=std::max(gap,allocate({5,7,100},{{0,2},{0,1},{1,0},{1,2}},{4,5,20,64},r));
    check({2,1,2,4});
    gap=std::max(gap,allocate({10,10},{{0},{0,1},{1}},{1e-10,5*9.99999*9.99999,4e-10},r));
    check({.00001,9.99999,.00001});
    if (!(gap<=1e-10))throw std::runtime_error("uncertified");
    std::cout<<"six constructed optima passed, max gap "<<gap<<"\n";
}
