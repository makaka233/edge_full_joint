#include "feasible.hpp"
#include <string>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace e192{extern thread_local std::string error;}
using namespace e192;
EXPORT void* e192_begin(int n,const int* ram,const int* disk,const uint8_t* pins){
    try{return new Feasible(22,n,ram,disk,ram+22,disk+22,pins);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
EXPORT void e192_free(Feasible* f){delete f;}
EXPORT int e192_choose(Feasible* f,int n,int prev,uint8_t* out){
    try{
        if(prev>=0)f->add(prev/n,prev%n);
        out[22*n]=f->covered();
        return f->mask(out)+out[22*n];
    }catch(const std::exception& e){error=e.what();return -1;}
}
