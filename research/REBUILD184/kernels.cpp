// Dense descriptor-to-template squared L2, in unsigned bytes.
// Every backend fills the complete row-major [query, template] uint32 matrix.
// The plain loop is compiled once without and once with LLVM vectorization.
#if defined(EXPLICIT_AVX2)
#include <immintrin.h>
#endif

using byte = unsigned char;
using u32 = unsigned int;
static_assert(sizeof(u32) == 4);

template<unsigned D>
static inline u32 squared_l2(const byte* a, const byte* b) {
    static_assert(D % 16 == 0 && D <= 128);  // D*255^2 <= 8,323,200
#if defined(EXPLICIT_AVX2)
    __m256i acc = _mm256_setzero_si256();
    for (unsigned k = 0; k < D; k += 16) {
        const auto qa = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a+k));
        const auto qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b+k));
        const auto d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(qa), _mm256_cvtepu8_epi16(qb));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, d));
    }
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return static_cast<u32>(_mm_cvtsi128_si32(v));
#else
    u32 sum = 0;
    for (unsigned k = 0; k < D; ++k) {
        const int d = int(a[k]) - int(b[k]);
        sum += u32(d*d);
    }
    return sum;
#endif
}

template<unsigned D>
static void compare(const byte* __restrict queries, const byte* __restrict templates,
                    u32* __restrict distances, unsigned n, unsigned m) {
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < m; ++j)
            distances[i*m+j] = squared_l2<D>(queries+i*D, templates+j*D);
}

extern "C" __declspec(dllexport) void match(const byte* queries, const byte* templates,
                                           u32* distances, unsigned n, unsigned m, unsigned d) {
    switch (d) {
        case 16:  return compare<16>(queries, templates, distances, n, m);
        case 32:  return compare<32>(queries, templates, distances, n, m);
        case 64:  return compare<64>(queries, templates, distances, n, m);
        case 128: return compare<128>(queries, templates, distances, n, m);
    }
}

// No static initialization, runtime, worker threads or process-wide configuration.
extern "C" int _DllMainCRTStartup(void*, unsigned, void*) { return 1; }
