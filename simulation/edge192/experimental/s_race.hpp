#pragma once
// REBUILD192 numerical experiment only. No engine or training dependencies.
// Caller supplies a separate system/replicate stream key, e.g. catalog192.key
// (split,index,("S-race-v1",replicate)). The two arms use distinct counters.
// Same key+arm deliberately couples policies in a common-noise comparison.
// One decision per request/stage. Revisits need a new address layout.
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace e192::srace {
using U32 = uint32_t;
using U64 = uint64_t;
static_assert(DBL_MANT_DIG == 53 && FLT_RADIX == 2, "binary64 required");
constexpr double ln2 = 0x1.62e42fefa39efp-1;
constexpr U32 default_words = 64;
enum class Kind : U32 { gumbel=0x53, tie=0x54 };
enum class Status { ok=0, invalid=1, exhausted=2, spread=3 };
struct Block { U32 a, b, c, d; };

// Philox4x32-10, as specified in Salmon et al. (SC11).
// https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
// See s_entropy.py for independent Random123 known-answer vectors.
inline Block permute(Block x, U64 seed) {
    U32 lo = U32(seed), hi = U32(seed >> 32);
    for (int r=0; r<10; ++r) {
        U64 u = U64(x.a)*0xd2511f53u, v = U64(x.c)*0xcd9e8d57u;
        x = {U32(v >> 32)^x.b^lo, U32(v), U32(u >> 32)^x.d^hi, U32(u)};
        lo += 0x9e3779b9u;
        hi += 0xbb67ae85u;
    }
    return x;
}

struct Address {
    U64 key, request;
    int arm, stage, node;
    bool valid() const {
        return (arm==0 || arm==1) && stage>=0 && stage<22 && node>=0 && node<=65535;
    }
    // Precondition valid(). [request:64][kind:8|arm:1|stage:7|node:16][block:32]
    Block counter(Kind k, U32 index) const {
        U32 tag = (U32(k)<<24) | (U32(arm)<<23) | (U32(stage)<<16) | U32(node);
        return {U32(request), U32(request>>32), tag, index};
    }
    Block at(Kind k, U32 index) const { return permute(counter(k,index),key); }
};

struct Words {
    Address address;
    U64 cached = 0;
    // Called in increasing order starting from zero, at most limit+1 words.
    U64 operator()(U32 i) {
        if (i&1) return cached;
        Block b = address.at(Kind::gumbel, i/2);
        cached = (U64(b.c)<<32) | b.d;
        return (U64(b.a)<<32) | b.b;
    }
};

struct Noise {
    Status status;
    double value;
    U64 reads;
    U64 exponent;
    bool upper;
};

inline unsigned leading(U64 x) { // x != 0
#if defined(__GNUC__) || defined(__clang__)
    return unsigned(__builtin_clzll(x));
#else
    unsigned n=0;
    while (!(x>>63)) { ++n; x <<= 1; }
    return n;
#endif
}

// Fold the stream into f=min(U,1-U). The run of identical initial bits ends
// at bit e (first bit numbered 1), f in [2^-e, 2^(1-e)). Read another 52
// bits after the leading one, truncating f downward with relative error
// at most 2^-52. The extra word is for the significand, never a new stream.
// If the run never ends within limit words, return a hard failure, never
// saturate, resample a node, skip a candidate or continue on another stream.
// Under ideal iid bits P(exhaustion)=2^(1-64*limit). Real keys are finite.
template<class Next>
inline Noise from_words(Next&& next, U32 limit=default_words) {
    if (!limit) return {Status::invalid,0,0,0,false};
    U64 w = next(0);
    const bool upper = (w>>63)!=0;
    const U64 flip = upper ? ~U64(0) : 0;
    w ^= flip;
    U32 i=0;
    while (!w) {
        if (++i == limit) return {Status::exhausted,0,limit,0,upper};
        w = next(i)^flip;
    }
    const unsigned z = leading(w);
    const U64 e = U64(i)*64 + z+1;
    U64 bits = w<<z;
    U64 reads = U64(i)+1;
    if (z>11) {
        bits |= (next(i+1)^flip)>>(64-z);
        ++reads;
    }
    const double m = double(bits>>11)*0x1p-52;
    // No 1-f cancellation. For e>=54, f<2^-53, replacing -log(1-f)
    // by f contributes at most -log(1-f) to the absolute Gumbel error.
    double g;
    if (upper && e<54) {
        g = -log(-log1p(-ldexp(m,-int(e))));
    } else {
        const double h = double(e)*ln2-log(m);
        g = upper ? h : -log(h);
    }
    return {Status::ok,g,reads,e,upper};
}

inline Noise draw(Address a, U32 limit=default_words) {
    if (!a.valid()) return {Status::invalid,0,0,0,false};
    return from_words(Words{a},limit);
}

// Rank a numerically exact tie by a separate full block, not iteration order.
// For a fixed key Philox permutes blocks, so distinct addresses cannot tie
// here. Individual 64-bit words and rounded noises can of course coincide.
inline bool higher(Block x, Block y) {
    if (x.a!=y.a) return x.a>y.a;
    if (x.b!=y.b) return x.b>y.b;
    if (x.c!=y.c) return x.c>y.c;
    return x.d>y.d;
}

struct Result { Status status; int node; U64 ties; };
// Standalone checked wrapper. Any failure invalidates the whole choice.
// The spread check is a conservative guard on the numerical transform's
// range, not a guarantee that every rare outcome occurs for some real key.
inline Result choose(U64 key, U64 request, int arm, int stage, const int* ids,
                     const double* logits, int n, U32 limit=default_words) {
    Address a{key,request,arm,stage,0};
    if (!a.valid() || !ids || !logits || n<1 || n>65536 || !limit)
        return {Status::invalid,-1,0};
    double peak = logits[0];
    for (int k=0; k<n; ++k) {
        a.node=ids[k];
        if (!a.valid() || !isfinite(logits[k])) return {Status::invalid,-1,0};
        for (int j=0; j<k; ++j) if (ids[k]==ids[j]) return {Status::invalid,-1,0};
        if (logits[k]>peak) peak=logits[k];
    }
    if (n==1) return {Status::ok,ids[0],0};
    double best = -INFINITY;
    int node=-1;
    U64 ties=0;
    for (int k=0; k<n; ++k) {
        a.node=ids[k];
        double gap=peak-logits[k];
        if (!(gap<=double(limit)*64*ln2)) return {Status::spread,-1,ties};
        Noise sample=draw(a,limit);
        if (sample.status!=Status::ok) return {sample.status,-1,ties};
        double value=sample.value-gap;
        bool win=value>best;
        if (value==best) {
            ++ties;
            Address b=a;
            b.node=node;
            win=higher(a.at(Kind::tie,0),b.at(Kind::tie,0));
        }
        if (win) { best=value; node=ids[k]; }
    }
    return {Status::ok,node,ties};
}
} // namespace e192::srace
