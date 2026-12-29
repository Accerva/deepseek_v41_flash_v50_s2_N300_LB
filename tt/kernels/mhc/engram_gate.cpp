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

// Core 48 Engram Gate Compute:
// Exact FP32 fold of 20 local worker tiles (CB 0 -> CB 16).
// Exact FP32 fold of 8 TP8 chip tiles in fixed logical order 0..7 (CB 0 -> CB 16).
// Hardware SFPU SIMD (ALL 32 tokens simultaneously in exact FP32!):
//    Input Tile 0 (dst_reg[0..11]): [x_sq[0..3], dot[0..3], k_sq[0..3]]
//    For h = 0..3:
//      d = dot[h] * rsqrt(x_sq[h]/5120 + 1e-20) * rsqrt(k_sq[h]/5120 + 1e-20) * (5120^-0.5)
//      root = copysign(sqrt(max(|d|, 1e-6)), d)
//      gate[h] = sigmoid(root) -> split into hi (dst_reg[h]) and lo (dst_reg[32 + h])
#ifdef TRISC_MATH
inline void sfpu_engram_gate_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;

    _llk_math_eltwise_sfpu_start_(0);

    // Setup exact 23-bit FP32 rsqrt constants directly (no math::reset_counters)
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;

    constexpr float inv_dim = 1.0f / 5120.0f;
    constexpr float inv_sqrt_dim = 0.013975424859373685f; // 5120^-0.5
    constexpr float eps = 1.0e-20f;
    constexpr float clamp_min = 1.0e-6f;

    // Compute root[0..3] into dst_reg[0..3]
    for (uint32_t h = 0; h < 4u; ++h) {
        {
            vFloat sx = vFloat(dst_reg[h]) * inv_dim + eps;
            dst_reg[16u + h] = _calculate_sqrt_body_<false, true, false>(sx);
        }
        {
            vFloat sk = vFloat(dst_reg[8u + h]) * inv_dim + eps;
            dst_reg[20u + h] = _calculate_sqrt_body_<false, true, false>(sk);
        }
        {
            vFloat d = vFloat(dst_reg[4u + h]) * vFloat(dst_reg[16u + h]) * vFloat(dst_reg[20u + h]) * inv_sqrt_dim;
            dst_reg[4u + h] = d; // save signed d in dst_reg[4 + h]
            vFloat a = abs(d);
            v_if(a < clamp_min) {
                a = clamp_min;
            }
            v_endif;
            dst_reg[24u + h] = a; // save clamped |d|
        }
        {
            vFloat a = dst_reg[24u + h];
            vFloat inv_a = _calculate_sqrt_body_<false, true, false>(a);
            vFloat root = vFloat(dst_reg[24u + h]) * inv_a;
            v_if(vFloat(dst_reg[4u + h]) < 0.0f) {
                root = -root;
            }
            v_endif;
            dst_reg[h] = root;
        }
    }

    // gate[h] = sigmoid(root[h]) -> split hi (dst_reg[h]) & lo (dst_reg[32 + h])
    sfpu_reciprocal_init<false, false>();
    for (uint32_t h = 0; h < 4u; ++h) {
        vFloat ex = _sfpu_exp_accurate_<true>(-vFloat(dst_reg[h]));
        vFloat g = sfpu_reciprocal_iter<2>(1.0f + ex);
        vFloat hi = convert<vFloat16b>(g, RoundMode::Nearest);
        vFloat lo = convert<vFloat16b>(g - hi, RoundMode::Nearest);
        dst_reg[h] = hi;
        dst_reg[32u + h] = lo;
    }

    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    compute_kernel_lib::detail::sfpu_reduce_fold_init<PoolType::SUM, DataFormat::Float32>();

    // Fold 20 local worker tiles (5 batches of 4) -> CB 16
    tile_regs_acquire();
    for (uint32_t b = 0; b < 20u; b += 4u) {
        cb_wait_front(0, 4);
        for (uint32_t j = 0; j < 4u; ++j) {
            compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(0, j, 0, 1,
                                                                                               (b == 0 && j == 0));
        }
        cb_pop_front(0, 4);
    }
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);

    // Fold 8 TP8 chip tiles (2 batches of 4, fixed logical order 0..7) -> CB 16
    tile_regs_acquire();
    for (uint32_t b = 0; b < 8u; b += 4u) {
        cb_wait_front(0, 4);
        for (uint32_t j = 0; j < 4u; ++j) {
            compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(0, j, 0, 1,
                                                                                               (b == 0 && j == 0));
        }
        cb_pop_front(0, 4);
    }
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);

    // Hardware SFPU Engram Gate -> CB 17 (2 BF16 tiles: [hi, lo])
    cb_wait_front(1, 1);
    tile_regs_acquire();
    copy_tile(1, 0, 0);
    MATH((sfpu_engram_gate_impl()));
    tile_regs_commit();

    pack_reconfig_data_format(17);
    cb_reserve_back(17, 2);
    tile_regs_wait();
    pack_tile(0, 17); // hi BF16
    pack_tile(1, 17); // lo BF16
    tile_regs_release();
    cb_push_back(17, 2);
    cb_pop_front(1, 1);
}
