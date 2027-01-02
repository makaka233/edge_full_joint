// Snapshot immediately BEFORE a decision tick. Arrays owned by Python are
// read-only and retained by parent. All mutable C++ state is value-owned.
#include "edge205.cpp"
API void* fork205(sim::Sim* src,uint64_t seed) {
    if(!src||src->time!=(src->frame+1)*300.||(src->frame+1)%3)return nullptr;
    auto* dst=new sim::Sim(*src);
    if(seed)dst->rng.x=seed;
    return dst;
}
