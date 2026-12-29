// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

#ifdef TRISC_MATH
inline void sfpu_split_hi_lo_impl(uint32_t src_tile, uint32_t hi_tile, uint32_t lo_tile) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t s_base = src_tile * 32u;
    const uint32_t h_base = hi_tile * 32u;
    const uint32_t l_base = lo_tile * 32u;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat v = sfpi::dst_reg[s_base + i];
        sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::vFloat lo = sfpi::convert<sfpi::vFloat16b>(v - hi, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[h_base + i] = hi;
        sfpi::dst_reg[l_base + i] = lo;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute v = dst[a] * dst[b] in exact FP32, then split into hi (dst[hi_t]) and lo (dst[lo_t]).
inline void sfpu_mul_and_split_impl(uint32_t a_tile, uint32_t b_tile, uint32_t hi_tile, uint32_t lo_tile) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ab = a_tile * 32u, bb = b_tile * 32u;
    const uint32_t hb = hi_tile * 32u, lb = lo_tile * 32u;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat v = sfpi::vFloat(sfpi::dst_reg[ab + i]) * sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::vFloat lo = sfpi::convert<sfpi::vFloat16b>(v - hi, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[hb + i] = hi;
        sfpi::dst_reg[lb + i] = lo;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Exact IEEE-754 FP32 SFPU sum + zero scratch tiles (immune to WH FPU acc_to_dest errata)
inline void sfpu_sum2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::dst_reg[ob + i] = sfpi::vFloat(sfpi::dst_reg[ab + i]) + sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void sfpu_acc2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[ob + i];
        acc += sfpi::vFloat(sfpi::dst_reg[ab + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ob + i] = acc;
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Bind convert<vFloat16b> to sfpi::vFloat before the register write so SFPSTORE uses FP32.
inline void sfpu_acc2_bf16_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[ob + i];
        acc += sfpi::vFloat(sfpi::dst_reg[ab + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::vFloat rounded = sfpi::convert<sfpi::vFloat16b>(acc, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[ob + i] = rounded;
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// Engram Merge Worker Compute (Cores 0..19):

void kernel_main() {
    compute_kernel_hw_startup(3, 16);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    // Copy FP32 x_state (CB 0, already exact BF16 from project_res=False) -> CB 20 (4 BF16 tiles)
    cb_wait_front(0, 4);
    reconfig_data_format_srca(0);
    copy_init(0);
    pack_reconfig_data_format(20);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t)
        copy_tile(0, t, t);
    tile_regs_commit();
    cb_reserve_back(20, 4);
    tile_regs_wait();
    for (uint32_t t = 0; t < 4u; ++t)
        pack_tile(t, 20);
    tile_regs_release();
    cb_push_back(20, 4);
    cb_pop_front(0, 4);

    cb_wait_front(20, 4);
    cb_wait_front(3, 1); // y_moe
    pack_reconfig_data_format(16);
    cb_reserve_back(16, 4);
    for (uint32_t k = 0; k < 4u; ++k) {
        tile_regs_acquire();
        // h_post[k] * y_moe
        cb_wait_front(4, 2);
        reconfig_data_format(3, 4);
        mul_bcast_cols_init(3, 4, false);
        mul_tiles_bcast_cols(3, 4, 0, 0, 1);
        mul_tiles_bcast_cols(3, 4, 0, 1, 2);
        MATH((sfpu_sum2_impl(0, 1, 2)));
        cb_pop_front(4, 2);
        // + sum_{t=0..3} h_res[t, k] * x[t]
        reconfig_data_format(20, 4);
        for (uint32_t t = 0; t < 4u; ++t) {
            cb_wait_front(4, 2);
            mul_bcast_cols_init(20, 4, false);
            mul_tiles_bcast_cols(20, 4, t, 0, 1);
            mul_tiles_bcast_cols(20, 4, t, 1, 2);
            MATH((sfpu_acc2_impl(0, 1, 2)));
            cb_pop_front(4, 2);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
    }
    cb_push_back(16, 4);
    cb_pop_front(20, 4);
    cb_pop_front(3, 1); // free CB 3 so reader can prefetch v_tile

    cb_wait_front(16, 4);
    cb_wait_front(5, 4); // key[0..3]
    cb_wait_front(2, 4); // qk_w[0..3] (FP32)
    pack_reconfig_data_format(18);
    cb_reserve_back(18, 24);
    for (uint32_t h = 0; h < 4u; ++h) {
        // (a) x_res[h]^2 -> hi/lo
        reconfig_data_format(16, 16);
        mul_init(16, 16, false);
        tile_regs_acquire();
        mul_tiles(16, 16, h, h, 0);
        MATH((sfpu_split_hi_lo_impl(0, 1, 2)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, 18);
        pack_tile(2, 18);
        tile_regs_release();

        // (b) (x_res[h] * key[h]) * qk_w[h] -> hi/lo (exact FP32 SFPU)
        tile_regs_acquire();
        reconfig_data_format(16, 5);
        mul_init(16, 5, false);
        mul_tiles(16, 5, h, h, 0);
        reconfig_data_format_srca(2);
        copy_init(2);
        copy_tile(2, h, 1);
        MATH((sfpu_mul_and_split_impl(0, 1, 1, 2)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, 18);
        pack_tile(2, 18);
        tile_regs_release();

        // (c) key[h]^2 -> hi/lo
        reconfig_data_format(5, 5);
        mul_init(5, 5, false);
        tile_regs_acquire();
        mul_tiles(5, 5, h, h, 0);
        MATH((sfpu_split_hi_lo_impl(0, 1, 2)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, 18);
        pack_tile(2, 18);
        tile_regs_release();
    }
    cb_push_back(18, 24);
    cb_pop_front(5, 4);
    cb_pop_front(2, 4);

    // Sum all 12 terms across 32 cols into 1 FP32 tile (cols 0..11) via HiFi4 matmul with ones_eng (CB 6)
    cb_wait_front(18, 24);
    cb_wait_front(6, 12);
    reconfig_data_format(18, 6);
    matmul_init(18, 6);
    pack_reconfig_data_format(19);
    tile_regs_acquire();
    for (uint32_t h = 0; h < 4u; ++h) {
        matmul_tiles(18, 6, 6u * h + 0u, h, 0);      // x_sq_hi -> col h
        matmul_tiles(18, 6, 6u * h + 1u, h, 0);      // x_sq_lo -> col h
        matmul_tiles(18, 6, 6u * h + 2u, 4u + h, 0); // dot_hi  -> col 4+h
        matmul_tiles(18, 6, 6u * h + 3u, 4u + h, 0); // dot_lo  -> col 4+h
        matmul_tiles(18, 6, 6u * h + 4u, 8u + h, 0); // k_sq_hi -> col 8+h
        matmul_tiles(18, 6, 6u * h + 5u, 8u + h, 0); // k_sq_lo -> col 8+h
    }
    tile_regs_commit();
    cb_reserve_back(19, 1);
    tile_regs_wait();
    pack_tile(0, 19);
    tile_regs_release();
    cb_push_back(19, 1);
    cb_pop_front(18, 24);
    cb_pop_front(6, 12);

    cb_wait_front(3, 1); // v_tile (prefetched during Wave A)
    pack_reconfig_data_format(21);
    for (uint32_t h = 0; h < 4u; ++h) {
        cb_wait_front(7, 2); // gate_hi[h], gate_lo[h]
        cb_reserve_back(21, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(16);
        copy_init(16);
        copy_tile(16, h, 0);
        reconfig_data_format(3, 7);
        mul_bcast_cols_init(3, 7, false);
        mul_tiles_bcast_cols(3, 7, 0, 0, 1); // v * gate_hi
        mul_tiles_bcast_cols(3, 7, 0, 1, 2); // v * gate_lo
        MATH((sfpu_acc2_bf16_impl(0, 1, 2)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 21);
        tile_regs_release();
        cb_push_back(21, 1);
        cb_pop_front(7, 2);
    }
    cb_pop_front(16, 4);
    cb_pop_front(3, 1);
}
