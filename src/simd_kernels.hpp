#pragma once
/**
 * @file simd_kernels.hpp
 * @brief Vector versions of the search's integer loops, written once over a vector type and built for each instruction
 *        set. Exact: they give the same integers as the loops in optimizer.cpp.
 */

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define FLACOUT_SIMD_X86 1
#  include <immintrin.h>
#else
#  define FLACOUT_SIMD_X86 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  define FLACOUT_INLINE __forceinline
#else
#  define FLACOUT_INLINE inline __attribute__((always_inline))
#endif

namespace flacoutcpp::simd {

/// The parameters whose sums the last candidate needed: the next one most likely needs the same.
struct RiceWindow {
    int lo    = 0;
    int width = 16; ///< 8, 12 or all 16
    int wait  = 0;  ///< passes at 12 or 16 before looking again whether fewer would do
};

/// The samples in 16-bit pieces, for pmaddwd: x = high * 2^15 + low. Both have one readable slot in front.
struct Samples16 {
    const int16_t* low  = nullptr;
    const int16_t* high = nullptr; ///< null when every sample fits 16 bits, and low holds it whole
};

struct Kernels {
    /// Rice bits of the residuals from `order` on, the best partition order included. False when it doesn't apply.
    bool (*rice)(const int32_t* residuals, uint32_t bsize, uint32_t order, int max_p_order, RiceWindow& window,
                 uint32_t* bits);
    /// Residuals of a whole predictor and what the shift drops, from sample `i`. Returns where it stopped.
    uint32_t (*full)(const Samples16& s, const int32_t* samples, uint32_t i, uint32_t bsize, const int32_t* qc,
                     int order, int shift, int32_t* residuals, int32_t* fraction);
    /// The same after one more bit of precision: every coefficient became 2 * q + c.
    uint32_t (*delta)(const int32_t* samples, uint32_t i, uint32_t bsize, const int* off, const int32_t* c, int taps,
                      int shift, int32_t* residuals, int32_t* fraction);
};

/// Null when the build or the CPU has no AVX2.
const Kernels* avx2_kernels();

// everything below is private to each source file: the same names are built for different instruction sets
namespace {

#if FLACOUT_SIMD_X86
struct Sse2 {
    using T = __m128i;
    static constexpr uint32_t N = 4;
    static FLACOUT_INLINE T load(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
    static FLACOUT_INLINE void store(void* p, T v) { _mm_storeu_si128(static_cast<__m128i*>(p), v); }
    static FLACOUT_INLINE T zero() { return _mm_setzero_si128(); }
    static FLACOUT_INLINE T set(int32_t x) { return _mm_set1_epi32(x); }
    static FLACOUT_INLINE T add(T a, T b) { return _mm_add_epi32(a, b); }
    static FLACOUT_INLINE T sub(T a, T b) { return _mm_sub_epi32(a, b); }
    static FLACOUT_INLINE T or_(T a, T b) { return _mm_or_si128(a, b); }
    static FLACOUT_INLINE T and_(T a, T b) { return _mm_and_si128(a, b); }
    static FLACOUT_INLINE T half(T a) { return _mm_srli_epi32(a, 1); }
    using Count = __m128i;
    static FLACOUT_INLINE Count count(int n) { return _mm_cvtsi32_si128(n); }
    static FLACOUT_INLINE T shr(T a, Count n) { return _mm_srl_epi32(a, n); }
    static FLACOUT_INLINE T sar(T a, Count n) { return _mm_sra_epi32(a, n); }
    static FLACOUT_INLINE T shl(T a, Count n) { return _mm_sll_epi32(a, n); }
    static FLACOUT_INLINE T folded(T r) { return _mm_xor_si128(_mm_add_epi32(r, r), _mm_srai_epi32(r, 31)); }
    static FLACOUT_INLINE T greater(T a, T b) { return _mm_cmpgt_epi32(a, b); }
    static FLACOUT_INLINE bool any(T mask) { return _mm_movemask_epi8(mask) != 0; }
    // both under 2^31
    static FLACOUT_INLINE T min(T a, T b) {
        const T m = _mm_cmpgt_epi32(a, b);
        return _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a));
    }
    static FLACOUT_INLINE T mul(T a, T b) {
        const T even = _mm_mul_epu32(a, b), odd = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));
        return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)),
                                  _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0)));
    }
    static FLACOUT_INLINE T mul16(T a, T b) { return _mm_madd_epi16(a, b); }
    // position of the highest set bit of a value in [1, 2^31), counted from 1
    static FLACOUT_INLINE T length(T a) {
        const T top = _mm_andnot_si128(_mm_srli_epi32(a, 1), a); // so that rounding never reaches the next power
        return _mm_sub_epi32(_mm_srli_epi32(_mm_castps_si128(_mm_cvtepi32_ps(top)), 23), _mm_set1_epi32(126));
    }
    static FLACOUT_INLINE uint32_t sum(T a) {
        a = _mm_add_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2)));
        a = _mm_add_epi32(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(2, 3, 0, 1)));
        return static_cast<uint32_t>(_mm_cvtsi128_si32(a));
    }
    // the even and the odd elements of a followed by b
    static FLACOUT_INLINE void split(T a, T b, T& even, T& odd) {
        const __m128 x = _mm_castsi128_ps(a), y = _mm_castsi128_ps(b);
        even = _mm_castps_si128(_mm_shuffle_ps(x, y, _MM_SHUFFLE(2, 0, 2, 0)));
        odd  = _mm_castps_si128(_mm_shuffle_ps(x, y, _MM_SHUFFLE(3, 1, 3, 1)));
    }
    static FLACOUT_INLINE void join(T even, T odd, T& a, T& b) {
        a = _mm_unpacklo_epi32(even, odd);
        b = _mm_unpackhi_epi32(even, odd);
    }
    // N numbers of each of N rows, turned so that a vector holds one of each; the first row may be elsewhere
    static FLACOUT_INLINE void columns(const int32_t* first, const int32_t* r, std::size_t stride, T* out) {
        const __m128 a = _mm_castsi128_ps(load(first)), b = _mm_castsi128_ps(load(r + stride));
        const __m128 c = _mm_castsi128_ps(load(r + 2 * stride)), d = _mm_castsi128_ps(load(r + 3 * stride));
        const __m128 e = _mm_unpacklo_ps(a, b), f = _mm_unpacklo_ps(c, d);
        const __m128 g = _mm_unpackhi_ps(a, b), h = _mm_unpackhi_ps(c, d);
        out[0] = _mm_castps_si128(_mm_movelh_ps(e, f));
        out[1] = _mm_castps_si128(_mm_movehl_ps(f, e));
        out[2] = _mm_castps_si128(_mm_movelh_ps(g, h));
        out[3] = _mm_castps_si128(_mm_movehl_ps(h, g));
    }
};
#endif

#if FLACOUT_SIMD_X86 && defined(__AVX2__)
struct Avx2 {
    using T = __m256i;
    static constexpr uint32_t N = 8;
    static FLACOUT_INLINE T load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
    static FLACOUT_INLINE void store(void* p, T v) { _mm256_storeu_si256(static_cast<__m256i*>(p), v); }
    static FLACOUT_INLINE T zero() { return _mm256_setzero_si256(); }
    static FLACOUT_INLINE T set(int32_t x) { return _mm256_set1_epi32(x); }
    static FLACOUT_INLINE T add(T a, T b) { return _mm256_add_epi32(a, b); }
    static FLACOUT_INLINE T sub(T a, T b) { return _mm256_sub_epi32(a, b); }
    static FLACOUT_INLINE T or_(T a, T b) { return _mm256_or_si256(a, b); }
    static FLACOUT_INLINE T and_(T a, T b) { return _mm256_and_si256(a, b); }
    static FLACOUT_INLINE T half(T a) { return _mm256_srli_epi32(a, 1); }
    using Count = __m256i;
    static FLACOUT_INLINE Count count(int n) { return _mm256_set1_epi32(n); }
    static FLACOUT_INLINE T shr(T a, Count n) { return _mm256_srlv_epi32(a, n); }
    static FLACOUT_INLINE T sar(T a, Count n) { return _mm256_srav_epi32(a, n); }
    static FLACOUT_INLINE T shl(T a, Count n) { return _mm256_sllv_epi32(a, n); }
    static FLACOUT_INLINE T folded(T r) { return _mm256_xor_si256(_mm256_add_epi32(r, r), _mm256_srai_epi32(r, 31)); }
    static FLACOUT_INLINE T greater(T a, T b) { return _mm256_cmpgt_epi32(a, b); }
    static FLACOUT_INLINE bool any(T mask) { return _mm256_movemask_epi8(mask) != 0; }
    static FLACOUT_INLINE T min(T a, T b) { return _mm256_min_epi32(a, b); }
    static FLACOUT_INLINE T mul(T a, T b) { return _mm256_mullo_epi32(a, b); }
    static FLACOUT_INLINE T mul16(T a, T b) { return _mm256_madd_epi16(a, b); }
    static FLACOUT_INLINE T length(T a) {
        const T top = _mm256_andnot_si256(_mm256_srli_epi32(a, 1), a);
        return _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(top)), 23),
                                _mm256_set1_epi32(126));
    }
    static FLACOUT_INLINE uint32_t sum(T a) {
        __m128i x = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
        return static_cast<uint32_t>(_mm_cvtsi128_si32(x));
    }
    static FLACOUT_INLINE void split(T a, T b, T& even, T& odd) {
        const __m256 x = _mm256_castsi256_ps(a), y = _mm256_castsi256_ps(b);
        const __m256 e = _mm256_shuffle_ps(x, y, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 o = _mm256_shuffle_ps(x, y, _MM_SHUFFLE(3, 1, 3, 1));
        even = _mm256_permute4x64_epi64(_mm256_castps_si256(e), _MM_SHUFFLE(3, 1, 2, 0));
        odd  = _mm256_permute4x64_epi64(_mm256_castps_si256(o), _MM_SHUFFLE(3, 1, 2, 0));
    }
    static FLACOUT_INLINE void join(T even, T odd, T& a, T& b) {
        const T lo = _mm256_unpacklo_epi32(even, odd), hi = _mm256_unpackhi_epi32(even, odd);
        a = _mm256_permute2x128_si256(lo, hi, 0x20);
        b = _mm256_permute2x128_si256(lo, hi, 0x31);
    }
    static FLACOUT_INLINE __m256 two(const int32_t* low, const int32_t* high) {
        return _mm256_castsi256_ps(_mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(low))),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(high)), 1));
    }
    static FLACOUT_INLINE void columns(const int32_t* first, const int32_t* r, std::size_t stride, T* out) {
        for (int at = 0; at < 8; at += 4) {
            const __m256 a = two(first + at, r + 4 * stride + at), b = two(r + stride + at, r + 5 * stride + at);
            const __m256 c = two(r + 2 * stride + at, r + 6 * stride + at);
            const __m256 d = two(r + 3 * stride + at, r + 7 * stride + at);
            const __m256 e = _mm256_unpacklo_ps(a, b), f = _mm256_unpacklo_ps(c, d);
            const __m256 g = _mm256_unpackhi_ps(a, b), h = _mm256_unpackhi_ps(c, d);
            out[at]     = _mm256_castps_si256(_mm256_shuffle_ps(e, f, _MM_SHUFFLE(1, 0, 1, 0)));
            out[at + 1] = _mm256_castps_si256(_mm256_shuffle_ps(e, f, _MM_SHUFFLE(3, 2, 3, 2)));
            out[at + 2] = _mm256_castps_si256(_mm256_shuffle_ps(g, h, _MM_SHUFFLE(1, 0, 1, 0)));
            out[at + 3] = _mm256_castps_si256(_mm256_shuffle_ps(g, h, _MM_SHUFFLE(3, 2, 3, 2)));
        }
    }
};
#endif

#if !FLACOUT_SIMD_X86 && (defined(__clang__) || defined(__GNUC__))
// the compilers' own vectors: NEON where there is one
struct Generic4 {
    typedef uint32_t T __attribute__((vector_size(16)));
    typedef int32_t  S __attribute__((vector_size(16)));
    typedef float    F __attribute__((vector_size(16)));
    static constexpr uint32_t N = 4;
    static FLACOUT_INLINE T load(const void* p) { T v; __builtin_memcpy(&v, p, 16); return v; }
    static FLACOUT_INLINE void store(void* p, T v) { __builtin_memcpy(p, &v, 16); }
    static FLACOUT_INLINE T zero() { return T{}; }
    static FLACOUT_INLINE T set(int32_t x) { const uint32_t u = static_cast<uint32_t>(x); return T{u, u, u, u}; }
    static FLACOUT_INLINE T add(T a, T b) { return a + b; }
    static FLACOUT_INLINE T or_(T a, T b) { return a | b; }
    static FLACOUT_INLINE T and_(T a, T b) { return a & b; }
    static FLACOUT_INLINE T half(T a) { return a >> 1; }
    using Count = T;
    static FLACOUT_INLINE Count count(int n) { return set(n); }
    static FLACOUT_INLINE T shr(T a, Count n) { return a >> n; }
    static FLACOUT_INLINE T folded(T r) { return (r + r) ^ (T)((S)r >> 31); }
    static FLACOUT_INLINE T greater(T a, T b) { return (T)((S)a > (S)b); }
    static FLACOUT_INLINE bool any(T mask) { return (mask[0] | mask[1] | mask[2] | mask[3]) != 0; }
    static FLACOUT_INLINE T min(T a, T b) { const T m = greater(a, b); return (m & b) | (~m & a); }
    static FLACOUT_INLINE T mul(T a, T b) { return a * b; }
    static FLACOUT_INLINE T length(T a) {
        const S top = (S)(a & ~(a >> 1));
        const F f = {static_cast<float>(top[0]), static_cast<float>(top[1]), static_cast<float>(top[2]),
                     static_cast<float>(top[3])};
        return ((T)f >> 23) - set(126);
    }
    static FLACOUT_INLINE uint32_t sum(T a) { return a[0] + a[1] + a[2] + a[3]; }
#if defined(__clang__)
#  define FLACOUT_SHUFFLE(a, b, w, x, y, z) __builtin_shufflevector(a, b, w, x, y, z)
#else
#  define FLACOUT_SHUFFLE(a, b, w, x, y, z) __builtin_shuffle(a, b, T{w, x, y, z})
#endif
    static FLACOUT_INLINE void split(T a, T b, T& even, T& odd) {
        even = FLACOUT_SHUFFLE(a, b, 0, 2, 4, 6);
        odd  = FLACOUT_SHUFFLE(a, b, 1, 3, 5, 7);
    }
    static FLACOUT_INLINE void columns(const int32_t* first, const int32_t* r, std::size_t stride, T* out) {
        const T a = load(first), b = load(r + stride), c = load(r + 2 * stride), d = load(r + 3 * stride);
        const T e = FLACOUT_SHUFFLE(a, b, 0, 4, 1, 5), f = FLACOUT_SHUFFLE(c, d, 0, 4, 1, 5);
        const T g = FLACOUT_SHUFFLE(a, b, 2, 6, 3, 7), h = FLACOUT_SHUFFLE(c, d, 2, 6, 3, 7);
        out[0] = FLACOUT_SHUFFLE(e, f, 0, 1, 4, 5);
        out[1] = FLACOUT_SHUFFLE(e, f, 2, 3, 6, 7);
        out[2] = FLACOUT_SHUFFLE(g, h, 0, 1, 4, 5);
        out[3] = FLACOUT_SHUFFLE(g, h, 2, 3, 6, 7);
    }
#undef FLACOUT_SHUFFLE
};
#endif

constexpr uint32_t kMaxParts = 256;

// sums[k][p]: the folded residuals of partition p, each shifted right by lo + k, summed
struct RiceSums {
    alignas(32) uint32_t sums[16][kMaxParts];
    alignas(32) uint32_t ors[kMaxParts];
};

// Rows, 8 or 12, of sums from `lo`. A vector goes over V::N partitions at once, one lane each, so no partition's sums
// have to be added up across lanes. They wrap around when too large: the caller tells from the ors.
template <class V, int Rows>
void scan_rice(const int32_t* residuals, uint32_t order, uint32_t parts, uint32_t p_size, int lo,
               uint32_t (*sums)[kMaxParts], uint32_t* ors) {
    using T = typename V::T;
    // the warm-up samples count as zeros
    int32_t head[32 + V::N];
    const uint32_t head_size = (order + V::N - 1) / V::N * V::N;
    for (uint32_t i = 0; i < head_size; ++i) head[i] = i < order ? 0 : residuals[i];

    const auto shift = V::count(lo);
    for (uint32_t p = 0; p < parts; p += V::N) {
        T a0 = V::zero(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0, all = a0;
        T a8 = a0, a9 = a0, a10 = a0, a11 = a0;
        const int32_t* rows = residuals + static_cast<std::size_t>(p) * p_size;
        for (uint32_t i = 0; i < p_size; i += V::N) {
            T u[V::N];
            V::columns(p == 0 && i < head_size ? head + i : rows + i, rows + i, p_size, u);
            for (uint32_t j = 0; j < V::N; ++j) {
                T x = V::folded(u[j]);
                all = V::or_(all, x);
                x = V::shr(x, shift);
                a0 = V::add(a0, x); x = V::half(x);
                a1 = V::add(a1, x); x = V::half(x);
                a2 = V::add(a2, x); x = V::half(x);
                a3 = V::add(a3, x); x = V::half(x);
                a4 = V::add(a4, x); x = V::half(x);
                a5 = V::add(a5, x); x = V::half(x);
                a6 = V::add(a6, x); x = V::half(x);
                a7 = V::add(a7, x);
                if constexpr (Rows == 12) {
                    x = V::half(x);
                    a8 = V::add(a8, x);  x = V::half(x);
                    a9 = V::add(a9, x);  x = V::half(x);
                    a10 = V::add(a10, x); x = V::half(x);
                    a11 = V::add(a11, x);
                }
            }
        }
        if constexpr (Rows == 12) {
            V::store(sums[8] + p, a8);   V::store(sums[9] + p, a9);
            V::store(sums[10] + p, a10); V::store(sums[11] + p, a11);
        }
        V::store(sums[0] + p, a0); V::store(sums[1] + p, a1); V::store(sums[2] + p, a2); V::store(sums[3] + p, a3);
        V::store(sums[4] + p, a4); V::store(sums[5] + p, a5); V::store(sums[6] + p, a6); V::store(sums[7] + p, a7);
        V::store(ors + p, all);
    }
}

// the partitions' sizes, V::N from p; those past the last one count nothing
template <class V>
FLACOUT_INLINE typename V::T part_sizes(uint32_t p, uint32_t parts, uint32_t p_size, uint32_t order) {
    if (p != 0 && p + V::N <= parts) return V::set(static_cast<int32_t>(p_size));
    int32_t n[V::N];
    for (uint32_t i = 0; i < V::N; ++i) n[i] = p + i < parts ? static_cast<int32_t>(p_size) : 0;
    if (p == 0) n[0] -= static_cast<int32_t>(order);
    return V::load(n);
}

enum class Fit { Yes, TooHigh, TooLow, Neither };

template <class T>
struct RiceTotals { T coded4, coded5, least, low_bad, high_bad; };

// One partition order: the best parameter of each partition for both codings, or the residuals as they are.
template <class V, int Width, bool Finest, bool Both>
FLACOUT_INLINE RiceTotals<typename V::T> price_order(const RiceSums& s, uint32_t parts, uint32_t p_size,
                                                     uint32_t order, int lo) {
    using T = typename V::T;
    constexpr int kLast4 = 14; // the largest parameter of the 4-bit coding
    RiceTotals<T> t{V::zero(), V::zero(), V::zero(), V::zero(), V::zero()};
    const T start = V::set(lo + 1), one = V::set(1), escape = V::set(5);
    for (uint32_t p = 0; p < parts; p += V::N) {
        const T n = part_sizes<V>(p, parts, p_size, order);
        T fixed = V::mul(n, start);
        T last = V::add(V::load(s.sums[0] + p), fixed), low4 = last, low = last;
        for (int k = 1; k < Width; ++k) {
            fixed = V::add(fixed, n);
            const T sum = V::load(s.sums[k] + p), here = V::add(sum, fixed);
            if constexpr (Finest) {
                // A sum is twice the next one plus as many as have that bit, at most n: so the next parameter up can't
                // do better from a sum of n or less, nor the next one down from n or more.
                if (k == 1)
                    t.low_bad = V::or_(t.low_bad, V::and_(V::greater(here, last), V::greater(n, V::load(s.sums[0] + p))));
                if (k == Width - 1)
                    t.high_bad = V::or_(t.high_bad, V::and_(V::greater(last, here), V::greater(sum, n)));
            }
            last = here;
            low = V::min(low, here);
            if constexpr (Both) if (lo + k <= kLast4) low4 = low;
        }
        if constexpr (!Both) low4 = low;
        const T bare = V::mul(n, V::length(V::or_(V::load(s.ors + p), one))), plain = V::add(bare, escape);
        t.least = V::add(t.least, V::min(low, bare));
        // lanes past the last partition hold zeros
        t.coded4 = V::add(t.coded4, V::min(low4, plain));
        if constexpr (Both) t.coded5 = V::add(t.coded5, V::min(low, plain));
    }
    return t;
}

// The cheapest total over every partition order from `parts` partitions down to one, for parameters lo..lo+Width-1,
// where lo is at most 14. Both: the last one is past 14, where only the 5-bit coding goes.
// bits(k) is convex in k (see calculate_rice_cost), and joining two partitions adds their curves: when no curve of the
// finest order would go lower past either end of the window, none does in any coarser order.
template <class V, int Width, bool Both>
Fit price_rice(RiceSums& s, uint32_t parts, uint32_t p_size, uint32_t order, int lo, uint32_t* bits) {
    using T = typename V::T;
    uint32_t best = UINT32_MAX;
    for (bool finest = true;; finest = false) {
        const RiceTotals<T> t = finest ? price_order<V, Width, true, Both>(s, parts, p_size, order, lo)
                                       : price_order<V, Width, false, Both>(s, parts, p_size, order, lo);
        if (finest) {
            const bool low_end = lo > 0 && V::any(t.low_bad), high_end = V::any(t.high_bad);
            if (low_end || high_end) return low_end && high_end ? Fit::Neither : low_end ? Fit::TooHigh : Fit::TooLow;
        }
        const uint32_t sum4 = V::sum(t.coded4) + 4 * parts;
        if (sum4 < best) best = sum4;
        // where no curve turns past 14, the longer parameters of the 5-bit coding only cost more
        if constexpr (Both) {
            const uint32_t sum5 = V::sum(t.coded5) + 5 * parts;
            if (sum5 < best) best = sum5;
        }
        // a coarser order can't spend less than this on the residuals
        if (parts == 1 || V::sum(t.least) + 4 >= best) break;

        parts /= 2;
        p_size *= 2;
        for (int k = 0; k < Width; ++k)
            for (uint32_t p = 0; p < parts; p += V::N) {
                T even, odd;
                V::split(V::load(s.sums[k] + 2 * p), 2 * parts > V::N ? V::load(s.sums[k] + 2 * p + V::N) : V::zero(),
                         even, odd);
                V::store(s.sums[k] + p, V::add(even, odd));
            }
        for (uint32_t p = 0; p < parts; p += V::N) {
            T even, odd;
            V::split(V::load(s.ors + 2 * p), 2 * parts > V::N ? V::load(s.ors + 2 * p + V::N) : V::zero(), even, odd);
            V::store(s.ors + p, V::or_(even, odd));
        }
    }
    *bits = best;
    return Fit::Yes;
}

// where the next candidate should look, from the sums of a wide pass
template <class V>
void place_window(const RiceSums& s, uint32_t parts, uint32_t p_size, uint32_t order, int lo, RiceWindow& window) {
    // the lowest and the highest parameter that has to be there, as the checks of price_order see it
    int first = 30, last = 0;
    for (uint32_t p = 0; p < parts; ++p) {
        const uint32_t n = p == 0 ? p_size - order : p_size;
        int k = 0;
        while (k < 15 && s.sums[k + 1][p] + n < s.sums[k][p]) ++k;
        const int low = lo + k - (s.sums[k][p] < n ? 1 : 0), high = lo + k + (s.sums[k][p] > n ? 1 : 0);
        if (low < first) first = low;
        if (high > last) last = high;
    }
    // what's left over goes above
    window.wait  = 15;
    window.lo    = first < 0 ? 0 : first > 14 ? 14 : first;
    const int span = last - window.lo + 1;
    window.width = span <= 8 ? 8 : span <= 12 ? 12 : 16;
}

template <class V>
bool rice_bits(const int32_t* residuals, uint32_t bsize, uint32_t order, int max_p_order, RiceWindow& window,
               uint32_t* bits) {
    const uint32_t parts = 1u << max_p_order, p_size = bsize >> max_p_order;
    if (parts < V::N || p_size % V::N != 0 || order > 32) return false;

    RiceSums s;
    // every total has to stay under 2^31
    const auto fits = [&](int lo) {
        uint32_t all = 0;
        for (uint32_t p = 0; p < parts; ++p) all |= s.ors[p];
        return all < (1u << 31) && (static_cast<uint64_t>(all >> lo) + 32) * bsize < (uint64_t{1} << 31);
    };
    if (window.width == 8) {
        scan_rice<V, 8>(residuals, order, parts, p_size, window.lo, s.sums, s.ors);
        if (fits(window.lo) &&
            (window.lo + 7 > 14 ? price_rice<V, 8, true>(s, parts, p_size, order, window.lo, bits)
                                : price_rice<V, 8, false>(s, parts, p_size, order, window.lo, bits)) == Fit::Yes)
            return true;
        window.wait = 0;
    } else if (window.width == 12 && window.wait-- > 0) {
        scan_rice<V, 12>(residuals, order, parts, p_size, window.lo, s.sums, s.ors);
        if (fits(window.lo) &&
            (window.lo + 11 > 14 ? price_rice<V, 12, true>(s, parts, p_size, order, window.lo, bits)
                                 : price_rice<V, 12, false>(s, parts, p_size, order, window.lo, bits)) == Fit::Yes)
            return true;
        window.wait = 0;
    }
    for (int lo = 0; lo <= 8; lo += 8) {
        scan_rice<V, 8>(residuals, order, parts, p_size, lo, s.sums, s.ors);
        if (!fits(lo)) continue;
        scan_rice<V, 8>(residuals, order, parts, p_size, lo + 8, s.sums + 8, s.ors);
        if (window.wait-- <= 0) place_window<V>(s, parts, p_size, order, lo, window);
        const Fit fit = price_rice<V, 16, true>(s, parts, p_size, order, lo, bits);
        if (fit == Fit::Yes) return true;
        if (fit != Fit::TooLow) break;
    }
    window = {};
    return false;
}

#if FLACOUT_SIMD_X86
// the products of the samples before i, i + 1, ... with the coefficients, 8 * V::N of them, even and odd apart
template <class V>
FLACOUT_INLINE void products(const int16_t* x, const int32_t* pairs, int n, typename V::T* even, typename V::T* odd) {
    using T = typename V::T;
    constexpr std::size_t kStep = 2 * V::N;
    T e0 = V::zero(), e1 = e0, e2 = e0, e3 = e0, o0 = e0, o1 = e0, o2 = e0, o3 = e0;
    for (int t = 0; t < n; ++t) {
        const T q = V::set(pairs[t]);
        const int16_t* at = x - 2 - 2 * t;
        e0 = V::add(e0, V::mul16(V::load(at), q));
        o0 = V::add(o0, V::mul16(V::load(at + 1), q));
        e1 = V::add(e1, V::mul16(V::load(at + kStep), q));
        o1 = V::add(o1, V::mul16(V::load(at + kStep + 1), q));
        e2 = V::add(e2, V::mul16(V::load(at + 2 * kStep), q));
        o2 = V::add(o2, V::mul16(V::load(at + 2 * kStep + 1), q));
        e3 = V::add(e3, V::mul16(V::load(at + 3 * kStep), q));
        o3 = V::add(o3, V::mul16(V::load(at + 3 * kStep + 1), q));
    }
    even[0] = e0; even[1] = e1; even[2] = e2; even[3] = e3;
    odd[0] = o0; odd[1] = o1; odd[2] = o2; odd[3] = o3;
}

template <class V>
uint32_t full_residuals(const Samples16& s, const int32_t* samples, uint32_t i, uint32_t bsize, const int32_t* qc,
                        int order, int shift, int32_t* residuals, int32_t* fraction) {
    using T = typename V::T;
    // coefficients two by two, the later sample's first in memory's order
    int32_t pairs[16];
    int n = 0;
    for (int j = 0; j < order; j += 2) {
        const uint32_t newer = static_cast<uint32_t>(qc[j]), older = j + 1 < order ? static_cast<uint32_t>(qc[j + 1]) : 0;
        pairs[n++] = static_cast<int32_t>((newer << 16) | (older & 0xFFFF));
    }
    const auto down = V::count(shift), up = V::count(15 - shift);
    const T mask = V::set((1 << shift) - 1);
    for (; i + 8 * V::N <= bsize; i += 8 * V::N) {
        T even[4], odd[4], high_even[4], high_odd[4];
        products<V>(s.low + i, pairs, n, even, odd);
        if (s.high) products<V>(s.high + i, pairs, n, high_even, high_odd);
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t at = i + 2 * k * V::N;
            T a, b;
            V::join(even[k], odd[k], a, b);
            if (fraction) {
                V::store(fraction + at, V::and_(a, mask));
                V::store(fraction + at + V::N, V::and_(b, mask));
            }
            a = V::sar(a, down);
            b = V::sar(b, down);
            // the shift is 15 at most, so it takes nothing from the high part's product
            if (s.high) {
                T c, d;
                V::join(high_even[k], high_odd[k], c, d);
                a = V::add(a, V::shl(c, up));
                b = V::add(b, V::shl(d, up));
            }
            V::store(residuals + at, V::sub(V::load(samples + at), a));
            V::store(residuals + at + V::N, V::sub(V::load(samples + at + V::N), b));
        }
    }
    // the rest, 2 * N at a time
    for (; i + 2 * V::N <= bsize; i += 2 * V::N) {
        T e = V::zero(), o = e, high_e = e, high_o = e, a, b;
        for (int t = 0; t < n; ++t) {
            const T q = V::set(pairs[t]);
            const std::size_t at = static_cast<std::size_t>(i) - 2 - 2 * static_cast<std::size_t>(t);
            e = V::add(e, V::mul16(V::load(s.low + static_cast<std::ptrdiff_t>(at)), q));
            o = V::add(o, V::mul16(V::load(s.low + static_cast<std::ptrdiff_t>(at) + 1), q));
            if (!s.high) continue;
            high_e = V::add(high_e, V::mul16(V::load(s.high + static_cast<std::ptrdiff_t>(at)), q));
            high_o = V::add(high_o, V::mul16(V::load(s.high + static_cast<std::ptrdiff_t>(at) + 1), q));
        }
        V::join(e, o, a, b);
        if (fraction) {
            V::store(fraction + i, V::and_(a, mask));
            V::store(fraction + i + V::N, V::and_(b, mask));
        }
        a = V::sar(a, down);
        b = V::sar(b, down);
        if (s.high) {
            T c, d;
            V::join(high_e, high_o, c, d);
            a = V::add(a, V::shl(c, up));
            b = V::add(b, V::shl(d, up));
        }
        V::store(residuals + i, V::sub(V::load(samples + i), a));
        V::store(residuals + i + V::N, V::sub(V::load(samples + i + V::N), b));
    }
    return i;
}

template <class V>
uint32_t delta_residuals(const int32_t* samples, uint32_t i, uint32_t bsize, const int* off, const int32_t* c,
                         int taps, int shift, int32_t* residuals, int32_t* fraction) {
    using T = typename V::T;
    // nearly every correction is 1 or -1: those need no product
    int order[32], ones = 0, minus = 0, rest = 0;
    for (int t = 0; t < taps; ++t) if (c[t] == 1) order[ones++] = off[t];
    minus = ones;
    for (int t = 0; t < taps; ++t) if (c[t] == -1) order[minus++] = off[t];
    int32_t factor[32];
    rest = minus;
    for (int t = 0; t < taps; ++t)
        if (c[t] != 1 && c[t] != -1) { factor[rest] = c[t]; order[rest++] = off[t]; }

    const auto down = V::count(shift);
    const T mask = V::set((1 << shift) - 1);
    constexpr uint32_t N = V::N;
    for (; i + 8 * N <= bsize; i += 8 * N) {
        T a0 = V::zero(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        int t = 0;
        for (; t < ones; ++t) {
            const int32_t* x = samples + i - 1 - order[t];
            a0 = V::add(a0, V::load(x));         a1 = V::add(a1, V::load(x + N));
            a2 = V::add(a2, V::load(x + 2 * N)); a3 = V::add(a3, V::load(x + 3 * N));
            a4 = V::add(a4, V::load(x + 4 * N)); a5 = V::add(a5, V::load(x + 5 * N));
            a6 = V::add(a6, V::load(x + 6 * N)); a7 = V::add(a7, V::load(x + 7 * N));
        }
        for (; t < minus; ++t) {
            const int32_t* x = samples + i - 1 - order[t];
            a0 = V::sub(a0, V::load(x));         a1 = V::sub(a1, V::load(x + N));
            a2 = V::sub(a2, V::load(x + 2 * N)); a3 = V::sub(a3, V::load(x + 3 * N));
            a4 = V::sub(a4, V::load(x + 4 * N)); a5 = V::sub(a5, V::load(x + 5 * N));
            a6 = V::sub(a6, V::load(x + 6 * N)); a7 = V::sub(a7, V::load(x + 7 * N));
        }
        for (; t < rest; ++t) {
            const int32_t* x = samples + i - 1 - order[t];
            const T q = V::set(factor[t]);
            a0 = V::add(a0, V::mul(V::load(x), q));         a1 = V::add(a1, V::mul(V::load(x + N), q));
            a2 = V::add(a2, V::mul(V::load(x + 2 * N), q)); a3 = V::add(a3, V::mul(V::load(x + 3 * N), q));
            a4 = V::add(a4, V::mul(V::load(x + 4 * N), q)); a5 = V::add(a5, V::mul(V::load(x + 5 * N), q));
            a6 = V::add(a6, V::mul(V::load(x + 6 * N), q)); a7 = V::add(a7, V::mul(V::load(x + 7 * N), q));
        }
        const T a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t at = i + k * N;
            const T f = V::load(fraction + at), x = V::add(V::add(f, f), a[k]);
            V::store(residuals + at, V::sub(V::load(residuals + at), V::sar(x, down)));
            V::store(fraction + at, V::and_(x, mask));
        }
    }
    for (; i + N <= bsize; i += N) {
        T a = V::zero();
        int t = 0;
        for (; t < ones; ++t) a = V::add(a, V::load(samples + i - 1 - order[t]));
        for (; t < minus; ++t) a = V::sub(a, V::load(samples + i - 1 - order[t]));
        for (; t < rest; ++t) a = V::add(a, V::mul(V::load(samples + i - 1 - order[t]), V::set(factor[t])));
        const T f = V::load(fraction + i), x = V::add(V::add(f, f), a);
        V::store(residuals + i, V::sub(V::load(residuals + i), V::sar(x, down)));
        V::store(fraction + i, V::and_(x, mask));
    }
    return i;
}
#endif

} // namespace

} // namespace flacoutcpp::simd
