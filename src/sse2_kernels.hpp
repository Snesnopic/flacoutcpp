#pragma once
/**
 * @file sse2_kernels.hpp
 * @brief SSE2 versions of the integer loops MSVC leaves scalar. Exact: they give the same integers as the loops in
 *        optimizer.cpp.
 */

#include <cstdint>
#include <emmintrin.h>

namespace flacoutcpp::sse2 {

static __forceinline __m128i load(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
static __forceinline void store(void* p, __m128i v) { _mm_storeu_si128(static_cast<__m128i*>(p), v); }

// low 32 bits of a * c, where SSE4.1 has pmulld
static __forceinline __m128i mullo(__m128i a, __m128i c) {
    const __m128i even = _mm_mul_epu32(a, c);
    const __m128i odd  = _mm_mul_epu32(_mm_srli_epi64(a, 32), c);
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0)));
}

// samples - (pred >> shift), modulo 2^32. A logical shift does for shift <= 32: only the low half is kept.
static __forceinline __m128i residual4(__m128i samples, __m128i pred01, __m128i pred23, __m128i shift) {
    const __m128 a = _mm_castsi128_ps(_mm_srl_epi64(pred01, shift));
    const __m128 b = _mm_castsi128_ps(_mm_srl_epi64(pred23, shift));
    return _mm_sub_epi32(samples, _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0))));
}

// pred[i] = 2 * pred[i] + sum(c[t] * samples[i - 1 - off[t]]) and its residual, 32 samples at a time from i.
// The sums must fit an int32. Returns where it stopped.
static uint32_t update_residuals(const int32_t* samples, uint32_t i, uint32_t bsize, const int* off, const int32_t* c,
                                 int taps, int shift, int64_t* pred, int32_t* residuals) {
    const __m128i count = _mm_cvtsi32_si128(shift);
    for (; i + 32 <= bsize; i += 32) {
        __m128i a[8];
        for (auto& v : a) v = _mm_setzero_si128();
        for (int t = 0; t < taps; ++t) {
            const int32_t* s = samples + i - 1 - off[t];
            // nearly every correction is one of these two
            if (c[t] == 1) {
                for (int k = 0; k < 8; ++k) a[k] = _mm_add_epi32(a[k], load(s + 4 * k));
            } else if (c[t] == -1) {
                for (int k = 0; k < 8; ++k) a[k] = _mm_sub_epi32(a[k], load(s + 4 * k));
            } else {
                const __m128i m = _mm_set1_epi32(c[t]);
                for (int k = 0; k < 8; ++k) a[k] = _mm_add_epi32(a[k], mullo(load(s + 4 * k), m));
            }
        }
        for (int k = 0; k < 8; ++k) {
            const uint32_t at = i + 4 * k;
            const __m128i sign = _mm_srai_epi32(a[k], 31);
            __m128i lo = load(pred + at), hi = load(pred + at + 2);
            lo = _mm_add_epi64(_mm_add_epi64(lo, lo), _mm_unpacklo_epi32(a[k], sign));
            hi = _mm_add_epi64(_mm_add_epi64(hi, hi), _mm_unpackhi_epi32(a[k], sign));
            store(pred + at, lo);
            store(pred + at + 2, hi);
            store(residuals + at, residual4(load(samples + at), lo, hi, count));
        }
    }
    return i;
}

// residuals of a whole predictor with 64-bit sums, 16 samples at a time from i. Returns where it stopped.
static uint32_t residuals64(const int32_t* samples, uint32_t i, uint32_t bsize, const int32_t* qc, int order, int shift,
                            int64_t* pred, int32_t* residuals) {
    // pmuludq is unsigned: samples go in with 2^31 added, coefficients without their sign, and what that adds to
    // the sum doesn't depend on the samples
    const __m128i flip = _mm_set1_epi32(INT32_MIN);
    int64_t sum = 0;
    for (int j = 0; j < order; ++j) sum += qc[j];
    const int64_t added = sum * (int64_t{1} << 31);
    const __m128i bias = _mm_set_epi32(static_cast<int>(added >> 32), static_cast<int>(added),
                                       static_cast<int>(added >> 32), static_cast<int>(added));
    const __m128i count = _mm_cvtsi32_si128(shift);
    for (; i + 16 <= bsize; i += 16) {
        __m128i even[4], odd[4];
        for (auto& v : even) v = _mm_setzero_si128();
        for (auto& v : odd) v = _mm_setzero_si128();
        for (int j = 0; j < order; ++j) {
            const int32_t* s = samples + i - 1 - j;
            const __m128i m = _mm_set1_epi32(qc[j] < 0 ? -qc[j] : qc[j]);
            for (int k = 0; k < 4; ++k) {
                const __m128i x = _mm_xor_si128(load(s + 4 * k), flip);
                const __m128i e = _mm_mul_epu32(x, m), o = _mm_mul_epu32(_mm_srli_epi64(x, 32), m);
                even[k] = qc[j] < 0 ? _mm_sub_epi64(even[k], e) : _mm_add_epi64(even[k], e);
                odd[k]  = qc[j] < 0 ? _mm_sub_epi64(odd[k], o) : _mm_add_epi64(odd[k], o);
            }
        }
        for (int k = 0; k < 4; ++k) {
            const uint32_t at = i + 4 * k;
            const __m128i e = _mm_sub_epi64(even[k], bias), o = _mm_sub_epi64(odd[k], bias);
            const __m128i lo = _mm_unpacklo_epi64(e, o), hi = _mm_unpackhi_epi64(e, o);
            if (pred) {
                store(pred + at, lo);
                store(pred + at + 2, hi);
            }
            store(residuals + at, residual4(load(samples + at), lo, hi, count));
        }
    }
    return i;
}

// the same for sums that fit an int32
static uint32_t residuals32(const int32_t* samples, uint32_t i, uint32_t bsize, const int32_t* qc, int order, int shift,
                            int64_t* pred, int32_t* residuals) {
    const __m128i count = _mm_cvtsi32_si128(shift);
    for (; i + 16 <= bsize; i += 16) {
        __m128i a[4];
        for (auto& v : a) v = _mm_setzero_si128();
        for (int j = 0; j < order; ++j) {
            const int32_t* s = samples + i - 1 - j;
            const __m128i m = _mm_set1_epi32(qc[j]);
            for (int k = 0; k < 4; ++k) a[k] = _mm_add_epi32(a[k], mullo(load(s + 4 * k), m));
        }
        for (int k = 0; k < 4; ++k) {
            const uint32_t at = i + 4 * k;
            if (pred) {
                const __m128i sign = _mm_srai_epi32(a[k], 31);
                store(pred + at, _mm_unpacklo_epi32(a[k], sign));
                store(pred + at + 2, _mm_unpackhi_epi32(a[k], sign));
            }
            store(residuals + at, _mm_sub_epi32(load(samples + at), _mm_sra_epi32(a[k], count)));
        }
    }
    return i;
}

// out[k] = a[k] + b[k]; out may be a or b
static __forceinline void add_rows(uint64_t* out, const uint64_t* a, const uint64_t* b, int n) {
    int k = 0;
    for (; k + 2 <= n; k += 2) store(out + k, _mm_add_epi64(load(a + k), load(b + k)));
    for (; k < n; ++k) out[k] = a[k] + b[k];
}

} // namespace flacoutcpp::sse2
