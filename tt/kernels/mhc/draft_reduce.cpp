// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sqrt.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

#ifdef TRISC_MATH
// Derive inv_rms_v and split into BF16 high and low parts.
inline void sfpu_inv_rms_v_only_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;

    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;

    vFloat sv = vFloat(dst_reg[24]) * (1.0f / 5120.0f) + 1.0e-20f;
    vFloat v = _calculate_sqrt_body_<false, true, false>(sv);
    vFloat hi = convert<vFloat16b>(v, RoundMode::Nearest);
    vFloat lo = convert<vFloat16b>(v - hi, RoundMode::Nearest);
    dst_reg[24] = hi;
    dst_reg[32 + 24] = lo;
    _llk_math_eltwise_sfpu_done_();
}

// Run 20 Sinkhorn iterations while the workers normalize and exchange columns.
inline void sfpu_sinkhorn_only_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;

    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;

    vFloat inv_x;
    {
        vFloat sx = vFloat(dst_reg[25]) * (1.0f / 20480.0f) + 1.0e-20f;
        inv_x = _calculate_sqrt_body_<false, true, false>(sx);
        dst_reg[25] = inv_x;
    }

    // Affine transform: m[a] = dot[a] * inv_x * scale[...] + base[a]
    {
        vFloat s0 = vFloat(dst_reg[32 + 24]) * inv_x;
        for (uint32_t a = 0; a < 4; ++a) {
            dst_reg[a] = vFloat(dst_reg[a]) * s0 + vFloat(dst_reg[32 + a]);
        }
        vFloat s1 = vFloat(dst_reg[32 + 25]) * inv_x;
        for (uint32_t a = 4; a < 8; ++a) {
            dst_reg[a] = vFloat(dst_reg[a]) * s1 + vFloat(dst_reg[32 + a]);
        }
        vFloat s2 = vFloat(dst_reg[32 + 26]) * inv_x;
        for (uint32_t a = 8; a < 24; ++a) {
            dst_reg[a] = vFloat(dst_reg[a]) * s2 + vFloat(dst_reg[32 + a]);
        }
    }

    sfpu_reciprocal_init<false, false>();
    constexpr float eps = 1.0e-6f;

    for (uint32_t k = 0; k < 4; ++k) {
        vFloat ex = _sfpu_exp_accurate_<true>(-vFloat(dst_reg[k]));
        dst_reg[k] = sfpu_reciprocal_iter<2>(1.0f + ex) + eps;

        vFloat ex2 = _sfpu_exp_accurate_<true>(-vFloat(dst_reg[4 + k]));
        vFloat sig = sfpu_reciprocal_iter<2>(1.0f + ex2);
        dst_reg[4 + k] = sig + sig;
    }

    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t b = 8u + 4u * r;
        {
            vFloat peak = dst_reg[b + 0];
            vFloat p = dst_reg[b + 1];
            v_if(p > peak) {
                peak = p;
            }
            v_endif;
            p = dst_reg[b + 2];
            v_if(p > peak) {
                peak = p;
            }
            v_endif;
            p = dst_reg[b + 3];
            v_if(p > peak) {
                peak = p;
            }
            v_endif;
            dst_reg[28] = peak;
        }
        for (uint32_t h = 0; h < 4; ++h) {
            vFloat x = vFloat(dst_reg[b + h]) - vFloat(dst_reg[28]);
            dst_reg[b + h] = _sfpu_exp_accurate_<true>(x);
        }
        {
            vFloat s =
                (vFloat(dst_reg[b + 0]) + vFloat(dst_reg[b + 1])) + (vFloat(dst_reg[b + 2]) + vFloat(dst_reg[b + 3]));
            dst_reg[29] = sfpu_reciprocal_iter<2>(s);
        }
        for (uint32_t h = 0; h < 4; ++h) {
            dst_reg[b + h] = vFloat(dst_reg[b + h]) * vFloat(dst_reg[29]) + eps;
        }
    }

    for (uint32_t it = 0; it < 20; ++it) {
        if (it > 0) {
#pragma GCC unroll 4
            for (uint32_t j = 0; j < 16; j += 4) {
                vFloat s = ((vFloat(dst_reg[8 + j]) + vFloat(dst_reg[8 + j + 1])) +
                            (vFloat(dst_reg[8 + j + 2]) + vFloat(dst_reg[8 + j + 3]))) +
                           eps;
                dst_reg[29] = (it >= 18) ? sfpu_reciprocal_iter<2>(s) : sfpu_reciprocal_iter<1>(s);
#pragma GCC unroll 4
                for (uint32_t k = 0; k < 4; ++k) {
                    dst_reg[8 + j + k] = vFloat(dst_reg[8 + j + k]) * vFloat(dst_reg[29]);
                }
            }
        }
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            vFloat s = ((vFloat(dst_reg[8 + k]) + vFloat(dst_reg[12 + k])) +
                        (vFloat(dst_reg[16 + k]) + vFloat(dst_reg[20 + k]))) +
                       eps;
            dst_reg[29] = (it >= 18) ? sfpu_reciprocal_iter<2>(s) : sfpu_reciprocal_iter<1>(s);
            dst_reg[8 + k] = vFloat(dst_reg[8 + k]) * vFloat(dst_reg[29]);
            dst_reg[12 + k] = vFloat(dst_reg[12 + k]) * vFloat(dst_reg[29]);
            dst_reg[16 + k] = vFloat(dst_reg[16 + k]) * vFloat(dst_reg[29]);
            dst_reg[20 + k] = vFloat(dst_reg[20 + k]) * vFloat(dst_reg[29]);
        }
    }

    for (uint32_t k = 0; k < 24; ++k) {
        vFloat v = dst_reg[k];
        vFloat hi = convert<vFloat16b>(v, RoundMode::Nearest);
        vFloat lo = convert<vFloat16b>(v - hi, RoundMode::Nearest);
        dst_reg[k] = hi;
        dst_reg[32 + k] = lo;
    }

    _llk_math_eltwise_sfpu_done_();
}
#endif

// Fold in the same FP32 order, three additional inputs per accumulator load.
#ifdef DSV_FULL_FOLD
#ifdef TRISC_MATH
inline void dsv_merge3() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 32
    for (unsigned i = 0; i < 32; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[i];
        acc += sfpi::vFloat(sfpi::dst_reg[32u + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[64u + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[96u + i]);
        sfpi::dst_reg[i] = acc;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

template <unsigned Input, unsigned N> static inline void fold_grouped() {
    static_assert((N - 2) % 3 == 0);
    cb_wait_front(Input, N);
    copy_tile(Input, 0, 0);
    compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(Input, 1, 0, 1, false);
    for (unsigned j = 2; j < N; j += 3) {
        copy_tile(Input, j, 1);
        copy_tile(Input, j + 1, 2);
        copy_tile(Input, j + 2, 3);
        MATH((dsv_merge3()));
    }
    cb_pop_front(Input, N);
}

#endif

void kernel_main() {
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(0);

    // CB0 and CB2 provide local and TP8 partials. CB16 receives the FP32 sums.
    // CB1 provides norms and Sinkhorn inputs. CB17 returns packed coefficient pairs.
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    compute_kernel_lib::detail::sfpu_reduce_fold_init<PoolType::SUM, DataFormat::Float32>();

    // Fold 20 local worker tiles -> CB 16
    tile_regs_acquire();
    static_assert(get_compile_time_arg_val(2) == 1 && get_compile_time_arg_val(3) == 0);
#ifdef DSV_FULL_FOLD
    static_assert(get_compile_time_arg_val(4) == 1);
    fold_grouped<0, 20>();
#else
    static_assert(get_compile_time_arg_val(4) == 0);
    for (uint32_t b = 0; b < 20; b += 4) {
        cb_wait_front(0, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(0, j, 0, 1,
                                                                                               (b == 0 && j == 0));
        }
        cb_pop_front(0, 4);
    }
#endif
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);

    // CB2 is populated by the direct receiver in logical chip order.
    tile_regs_acquire();
#ifdef DSV_FULL_FOLD
    fold_grouped<2, 8>();
#else
    cb_wait_front(2, 8);
    for (unsigned j = 0; j < 8; ++j) {
        compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(2, j, 0, 1, j == 0);
    }
    cb_pop_front(2, 8);
#endif
    tile_regs_commit();
    // CB18 is the global FP32 sum consumed by the reader. CB16 is the
    // identically formatted local FP32 sum consumed only by the writer.
    pack_reconfig_data_format(18);
    cb_reserve_back(18, 1);
    tile_regs_wait();
    pack_tile(0, 18);
    tile_regs_release();
    cb_push_back(18, 1);

    // Push inv_rms_v to CB17 as soon as it is ready.
    cb_wait_front(1, 1);
    tile_regs_acquire();
    copy_tile(1, 0, 0);
    MATH((sfpu_inv_rms_v_only_impl()));
    tile_regs_commit();

    pack_reconfig_data_format(17);
    cb_reserve_back(17, 2);
    tile_regs_wait();
    pack_tile(0, 17); // inv_rms_v hi
    pack_tile(1, 17); // inv_rms_v lo
    tile_regs_release();
    cb_push_back(17, 2);
    cb_pop_front(1, 1);

    // Compute the Sinkhorn coefficients while workers exchange columns.
    if constexpr (DO_CONTROLS) {
        cb_wait_front(1, 2);
        tile_regs_acquire();
        copy_tile(1, 0, 0);
        copy_tile(1, 1, 1);
        MATH((sfpu_sinkhorn_only_impl()));
        tile_regs_commit();

        cb_reserve_back(17, 2);
        tile_regs_wait();
        pack_tile(0, 17); // mix_next hi
        pack_tile(1, 17); // mix_next lo
        tile_regs_release();
        cb_push_back(17, 2);
        cb_pop_front(1, 2);
    }
}
