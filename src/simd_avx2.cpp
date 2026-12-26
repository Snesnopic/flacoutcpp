// The AVX2 build of simd_kernels.hpp: only this file gets the compiler's AVX2 switch.
#include "simd_kernels.hpp"

namespace flacoutcpp::simd {

#if FLACOUT_SIMD_X86 && defined(__AVX2__)
namespace {

// partitions of 4 residuals, or fewer than 8 partitions, are too small for eight lanes
bool rice(const int32_t* residuals, uint32_t bsize, uint32_t order, int max_p_order, RiceWindow& window,
          uint32_t* bits) {
    if (max_p_order >= 3 && (bsize >> max_p_order) % 8 == 0)
        return rice_bits<Avx2>(residuals, bsize, order, max_p_order, window, bits);
    return rice_bits<Sse2>(residuals, bsize, order, max_p_order, window, bits);
}

} // namespace

const Kernels* avx2_kernels() {
    static constexpr Kernels kernels{rice, full_residuals<Avx2>, delta_residuals<Avx2>};
    return &kernels;
}
#else
const Kernels* avx2_kernels() { return nullptr; }
#endif

} // namespace flacoutcpp::simd
