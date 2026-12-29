// SPDX-License-Identifier: Apache-2.0
// P1.3 Fused 12-Core Q + KV RMSNorm Compute (Cores 32..39 = Q, 40..43 = KV).
// Exact FP32 sum-of-squares + hardware SFPU rsqrt(ss / D + 1e-20) + exact BF16 output.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_sqrt.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

#ifdef TRISC_MATH
inline void sfpu_split_hi_lo_impl(uint32_t src_tile, uint32_t hi_tile, uint32_t lo_tile) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t s_base = src_tile * 32u, h_base = hi_tile * 32u, l_base = lo_tile * 32u;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat v = sfpi::dst_reg[s_base + i];
        sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::vFloat lo = sfpi::convert<sfpi::vFloat16b>(v - hi, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[h_base + i] = hi;
        sfpi::dst_reg[l_base + i] = lo;
    }
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t DIM> inline void sfpu_rsqrt_split_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
    constexpr float inv_dim = 1.0f / static_cast<float>(DIM);
    vFloat s = vFloat(dst_reg[0]) * inv_dim + 1.0e-20f;
    vFloat inv = _calculate_sqrt_body_<false, true, false>(s);
    vFloat hi = convert<vFloat16b>(inv, RoundMode::Nearest);
    vFloat lo = convert<vFloat16b>(inv - hi, RoundMode::Nearest);
    dst_reg[0] = hi;
    dst_reg[32] = lo;
    _llk_math_eltwise_sfpu_done_();
}

// dst[0] = (dst[0] + dst[1]) * dst[2] in exact FP32
inline void sfpu_add2_mul_impl() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat s = sfpi::vFloat(sfpi::dst_reg[i]) + sfpi::vFloat(sfpi::dst_reg[32u + i]);
        sfpi::dst_reg[i] = s * sfpi::vFloat(sfpi::dst_reg[64u + i]);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t M_TILES = get_compile_time_arg_val(0);    // 5 for Q, 4 for KV
    constexpr uint32_t G_CORES = get_compile_time_arg_val(1);    // 8 for Q, 4 for KV
    constexpr uint32_t DIM = get_compile_time_arg_val(2);        // 1280 for Q, 512 for KV
    constexpr uint32_t IS_REDUCER = get_compile_time_arg_val(3); // 1 on Core 32 / Core 40

    compute_kernel_hw_startup(0, 16);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    // 1. Sum of squares across M_TILES -> split hi/lo -> CB 18 (2 BF16)
    cb_wait_front(0, M_TILES);
    reconfig_data_format(0, 0);
    mul_init(0, 0, true);
    pack_reconfig_data_format(18);
    tile_regs_acquire();
    for (uint32_t t = 0; t < M_TILES; ++t) {
        mul_tiles(0, 0, t, t, 0);
    }
    MATH((sfpu_split_hi_lo_impl(0, 1, 2)));
    tile_regs_commit();
    cb_reserve_back(18, 2);
    tile_regs_wait();
    pack_tile(1, 18);
    pack_tile(2, 18);
    tile_regs_release();
    cb_push_back(18, 2);

    // 2. Row sum into col 0 via HiFi4 matmul with ones_col0 (CB 6, BFP8_B) -> CB 19 (1 FP32)
    cb_wait_front(18, 2);
    cb_wait_front(6, 1);
    reconfig_data_format(6, 18); // SrcA=CB 6 (BFP8_B), SrcB=CB 18 (BF16)
    matmul_init(18, 6);
    pack_reconfig_data_format(19);
    tile_regs_acquire();
    matmul_tiles(18, 6, 0, 0, 0);
    matmul_tiles(18, 6, 1, 0, 0);
    tile_regs_commit();
    cb_reserve_back(19, 1);
    tile_regs_wait();
    pack_tile(0, 19);
    tile_regs_release();
    cb_push_back(19, 1);
    cb_pop_front(18, 2);
    cb_pop_front(6, 1);

    // 3. If group reducer: fold G_CORES FP32 tiles (CB 2) -> CB 19, then SFPU rsqrt(ss/D + eps) -> CB 17 (2 BF16)
    if constexpr (IS_REDUCER) {
        reconfig_data_format_srca(2);
        copy_init(2);
        compute_kernel_lib::detail::sfpu_reduce_fold_init<PoolType::SUM, DataFormat::Float32>();
        tile_regs_acquire();
        for (uint32_t b = 0; b < G_CORES; b += 4u) {
            cb_wait_front(2, 4);
            for (uint32_t j = 0; j < 4u; ++j) {
                compute_kernel_lib::detail::sfpu_copy_and_fold<PoolType::SUM, DataFormat::Float32>(2, j, 0, 1,
                                                                                                   (b == 0 && j == 0));
            }
            cb_pop_front(2, 4);
        }
        tile_regs_commit();
        cb_reserve_back(19, 1);
        tile_regs_wait();
        pack_tile(0, 19);
        tile_regs_release();
        cb_push_back(19, 1);

        // Wait for writer to repack col 0 into SFPU lane layout in CB 3 (1 FP32)
        cb_wait_front(3, 1);
        reconfig_data_format_srca(3);
        copy_init(3);
        tile_regs_acquire();
        copy_tile(3, 0, 0);
        MATH((sfpu_rsqrt_split_impl<DIM>()));
        tile_regs_commit();
        pack_reconfig_data_format(17);
        cb_reserve_back(17, 2);
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(1, 17);
        tile_regs_release();
        cb_push_back(17, 2);
        cb_pop_front(3, 1);
    }

    // 4. Scale every tile: y[t] = bf((x[t] * inv_hi + x[t] * inv_lo) * w[t]) -> CB 16 (M_TILES BF16)
    cb_wait_front(4, 2);       // inv_rms_hi, inv_rms_lo col-bcast BF16 tiles from writer
    cb_wait_front(1, M_TILES); // weight tiles (row 0 holds 32 weights)
    pack_reconfig_data_format(16);
    cb_reserve_back(16, M_TILES);
    for (uint32_t t = 0; t < M_TILES; ++t) {
        tile_regs_acquire();
        reconfig_data_format(0, 4);
        mul_bcast_cols_init(0, 4, false);
        mul_tiles_bcast_cols(0, 4, t, 0, 0); // dst[0] = x[t] * inv_hi
        mul_tiles_bcast_cols(0, 4, t, 1, 1); // dst[1] = x[t] * inv_lo
        // Copy pre-broadcast BF16 weight tile w[t] into dst[2]
        reconfig_data_format_srca(1);
        copy_init(1);
        copy_tile(1, t, 2);
        MATH((sfpu_add2_mul_impl()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
    }
    cb_push_back(16, M_TILES);
    cb_pop_front(4, 2);
    cb_pop_front(1, M_TILES);
    cb_pop_front(0, M_TILES);
}
