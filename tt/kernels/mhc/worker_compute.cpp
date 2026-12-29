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

// Split FP32 DEST tile `src_dst` into hi (dst `hi_dst`) and lo (dst `lo_dst`) BF16 residuals in hardware SFPU.
// Both hi_dst and lo_dst are exact BF16 values stored in FP32 DEST, ready to pack to BF16 CBs
#ifdef TRISC_MATH
inline void sfpu_split_hi_lo_impl(uint32_t src_tile, uint32_t hi_tile, uint32_t lo_tile) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t s_base = src_tile * 32u;
    const uint32_t h_base = hi_tile * 32u;
    const uint32_t l_base = lo_tile * 32u;
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat v = sfpi::dst_reg[s_base + i];
        sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        sfpi::vFloat lo = sfpi::convert<sfpi::vFloat16b>(v - hi, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[h_base + i] = hi;
        sfpi::dst_reg[l_base + i] = lo;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute dst[o] = dst[a] + dst[b] in exact IEEE-754 FP32 SFPU and clear dst[a], dst[b] to 0.
inline void sfpu_sum2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::dst_reg[ob + i] = sfpi::vFloat(sfpi::dst_reg[ab + i]) + sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ab + i] = z;
        sfpi::dst_reg[bb + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute dst[o] += dst[a] + dst[b] in exact IEEE-754 FP32 SFPU and clear dst[a], dst[b] to 0.
inline void sfpu_acc2_impl(uint32_t o, uint32_t a, uint32_t b) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u;
    sfpi::vFloat z = 0.0f;
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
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

// Compute dst[o] += dst[a] + dst[b] + dst[c] in exact IEEE-754 FP32 SFPU
inline void sfpu_acc3_impl(uint32_t o, uint32_t a, uint32_t b, uint32_t c) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ob = o * 32u, ab = a * 32u, bb = b * 32u, cb = c * 32u;
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[ob + i];
        acc += sfpi::vFloat(sfpi::dst_reg[ab + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[bb + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[cb + i]);
        sfpi::dst_reg[ob + i] = acc;
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute dst[o] = (dst[a] + dst[b]) * dst[w] in exact FP32 across all 32 vFloats of tile.
inline void sfpu_add2_mul_impl(uint32_t a, uint32_t b, uint32_t w, uint32_t o) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t ab = a * 32u, bb = b * 32u, wb = w * 32u, ob = o * 32u;
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat s = sfpi::vFloat(sfpi::dst_reg[ab + i]) + sfpi::vFloat(sfpi::dst_reg[bb + i]);
        sfpi::dst_reg[ob + i] = s * sfpi::vFloat(sfpi::dst_reg[wb + i]);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Compute dst[0] = (dst[0] + dst[1] + dst[2] + dst[3]) * 0.25f for tap_out
inline void sfpu_mean4_impl() {
    _llk_math_eltwise_sfpu_start_(0);
#ifdef DSV_PAIR
#pragma GCC unroll 4
#endif
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat s = sfpi::vFloat(sfpi::dst_reg[i]) + sfpi::vFloat(sfpi::dst_reg[32u + i]) +
                         sfpi::vFloat(sfpi::dst_reg[64u + i]) + sfpi::vFloat(sfpi::dst_reg[96u + i]);
        sfpi::dst_reg[i] = s * 0.25f;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

static inline void split_fp32_tile_to_bf16(uint32_t src_t, uint32_t hi_t, uint32_t lo_t) {
    MATH((sfpu_split_hi_lo_impl(src_t, hi_t, lo_t)));
}

static inline void sum2_tiles(uint32_t o, uint32_t a, uint32_t b) {
    MATH((sfpu_sum2_impl(o, a, b)));
}

static inline void acc2_tiles(uint32_t o, uint32_t a, uint32_t b) {
    MATH((sfpu_acc2_impl(o, a, b)));
}

static inline void acc3_tiles(uint32_t o, uint32_t a, uint32_t b, uint32_t c) {
    MATH((sfpu_acc3_impl(o, a, b, c)));
}

static inline void add2_mul_tiles(uint32_t a, uint32_t b, uint32_t w, uint32_t o) {
    MATH((sfpu_add2_mul_impl(a, b, w, o)));
}

static inline void mean4_tiles() {
    MATH((sfpu_mean4_impl()));
}

void kernel_main() {
    constexpr uint32_t HAS_Y = get_compile_time_arg_val(0);
    constexpr uint32_t FROM_MOE = get_compile_time_arg_val(1);
    constexpr uint32_t INIT_EMBED = get_compile_time_arg_val(2);
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(3);
    constexpr uint32_t PROJECT_RES = get_compile_time_arg_val(4);
    constexpr uint32_t SAVE_TAP = get_compile_time_arg_val(5);

    constexpr bool TO_MOE = get_compile_time_arg_val(6);
    constexpr bool SPLIT = get_compile_time_arg_val(8);
#ifdef DSV_PAIR
    // The Target and sweet Draft transport BFP8_B after BF16 rounding.
    static_assert(get_compile_time_arg_val(7) == 1 && SPLIT == PROJECT_RES);
#else
    // Only the control Draft transports the rounded BF16 tiles directly.
    static_assert(get_compile_time_arg_val(7) == 0 && !TO_MOE && !SPLIT && !SAVE_TAP);
    static_assert(FROM_MOE == HAS_Y && INIT_EMBED != HAS_Y && PROJECT_RES == DO_CONTROLS);
#endif
    // CBs:
    //  0: cb_x_in (4 FP32, UnpackToDestFp32)
    //  1: cb_y_fp32 (1 FP32, UnpackToDestFp32)
    //  2: cb_norm_fp32 (1 FP32, UnpackToDestFp32)
    //  3: cb_y_bf16 (1 BF16: MoE y or embed)
    //  4: cb_coef_p1 (BF16 col0 pairs from reader: h_post[0..3], h_pre[0..3])
    //  5: cb_fn (8 BFP8_B: hc_fn hi/lo for 4 streams)
    //  6: cb_ones (2 BFP8_B: ones_col24, ones_col25)
    //  7: cb_coef_p2 (BF16 col0 pairs from writer: inv_rms_v, h_res[16])
    // 16: cb_x_bf16 (4 BF16: x_new[0..3])
    // 17: cb_v_bf16 (1 BF16: v)
    // 18: cb_sq_bf16 (4 BF16: v2_hi, v2_lo, x2_hi, x2_lo)
    // 19: cb_partial_out (1 FP32: [dot[0..23], ss_v, ss_x, 0..0])
    // 20: cb_h_out (1 BF16: h_shard)
    // 21: cb_x_out (4 FP32: updated x_state)
    // 22: cb_tap_out (1 BF16: mean(x_new))
    // 23: cb_y_split (2 BF16: y_hi, y_lo when HAS_Y && !FROM_MOE)

    compute_kernel_hw_startup(3, 16);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    if constexpr (INIT_EMBED) {
        // All 4 streams = embed (CB 3, 1 BF16 tile), v = embed too
        cb_wait_front(3, 1);
        reconfig_data_format_srca(3);
        copy_init(3);
        pack_reconfig_data_format(16);
        tile_regs_acquire();
        copy_tile(3, 0, 0);
        tile_regs_commit();
        cb_reserve_back(16, 4);
        cb_reserve_back(17, 1);
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k)
            pack_tile(0, 16);
        pack_tile(0, 17);
        tile_regs_release();
        cb_push_back(16, 4);
        cb_push_back(17, 1);
        cb_pop_front(3, 1);
    } else {
        cb_wait_front(0, 4);
        if constexpr (HAS_Y) {
            if constexpr (!FROM_MOE) {
                // Split FP32 y (CB 1) into y_hi + y_lo (CB 23, BF16)
                cb_wait_front(1, 1);
                reconfig_data_format_srca(1);
                copy_init(1);
                pack_reconfig_data_format(23);
                tile_regs_acquire();
                copy_tile(1, 0, 0);
                split_fp32_tile_to_bf16(0, 1, 2);
                tile_regs_commit();
                cb_reserve_back(23, 2);
                tile_regs_wait();
                pack_tile(1, 23);
                pack_tile(2, 23);
                tile_regs_release();
                cb_push_back(23, 2);
                cb_pop_front(1, 1);
            } else {
                cb_wait_front(3, 1);
            }
            cb_reserve_back(16, 4);
            pack_reconfig_data_format(16);
#ifdef DSV_PAIR
            // Two x_new streams per configuration for the BF16 MoE path.
            // Slots 0,1 hold X and slots 2,3 hold the hi/lo products.
            // Each SFPU add clears both product slots before reuse.
            if constexpr (FROM_MOE) {
                for (uint32_t k = 0; k < 4; k += 2) {
                    cb_wait_front(4, 4);
                    tile_regs_acquire();
                    reconfig_data_format_srca(0);
                    copy_init(0);
                    copy_tile(0, k, 0);
                    copy_tile(0, k + 1, 1);
                    reconfig_data_format(3, 4);
                    mul_bcast_cols_init(3, 4, false);
                    mul_tiles_bcast_cols(3, 4, 0, 0, 2);
                    mul_tiles_bcast_cols(3, 4, 0, 1, 3);
                    acc2_tiles(0, 2, 3);
                    mul_tiles_bcast_cols(3, 4, 0, 2, 2);
                    mul_tiles_bcast_cols(3, 4, 0, 3, 3);
                    acc2_tiles(1, 2, 3);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, 16);
                    pack_tile(1, 16);
                    tile_regs_release();
                    cb_pop_front(4, 4);
                }
            } else
#endif
                for (uint32_t k = 0; k < 4; ++k) {
                    cb_wait_front(4, 2); // h_post_hi, h_post_lo for stream k
                    tile_regs_acquire();
                    reconfig_data_format_srca(0);
                    copy_init(0);
                    copy_tile(0, k, 0);
                    if constexpr (FROM_MOE) {
                        reconfig_data_format(3, 4);
                        mul_bcast_cols_init(3, 4, false);
                        mul_tiles_bcast_cols(3, 4, 0, 0, 1); // y * h_post_hi
                        mul_tiles_bcast_cols(3, 4, 0, 1, 2); // y * h_post_lo
                        acc2_tiles(0, 1, 2);
                    } else {
                        cb_wait_front(23, 2);
                        reconfig_data_format(23, 4);
                        mul_bcast_cols_init(23, 4, false);
                        mul_tiles_bcast_cols(23, 4, 0, 0, 1); // y_hi * h_post_hi
                        mul_tiles_bcast_cols(23, 4, 0, 1, 2); // y_hi * h_post_lo
                        mul_tiles_bcast_cols(23, 4, 1, 0, 3); // y_lo * h_post_hi
                        acc3_tiles(0, 1, 2, 3);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, 16);
                    tile_regs_release();
                    cb_pop_front(4, 2);
                }
            cb_push_back(16, 4);
            if constexpr (FROM_MOE) {
                cb_pop_front(3, 1);
            } else {
                cb_pop_front(23, 2);
            }
        } else {
            // HAS_Y == 0: copy FP32 x_state (CB 0) directly to BF16 CB 16
            reconfig_data_format_srca(0);
            copy_init(0);
            pack_reconfig_data_format(16);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k)
                copy_tile(0, k, k);
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k)
                pack_tile(k, 16);
            tile_regs_release();
            cb_push_back(16, 4);
        }
        cb_pop_front(0, 4);

        cb_wait_front(16, 4);
        reconfig_data_format(16, 4);
        pack_reconfig_data_format(17);
        mul_bcast_cols_init(16, 4, false);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            cb_wait_front(4, 2);
            mul_tiles_bcast_cols(16, 4, k, 0, 1);
            mul_tiles_bcast_cols(16, 4, k, 1, 2);
            if (k == 0)
                sum2_tiles(0, 1, 2);
            else
                acc2_tiles(0, 1, 2);
            cb_pop_front(4, 2);
        }
        tile_regs_commit();
        cb_reserve_back(17, 1);
        tile_regs_wait();
        pack_tile(0, 17);
        tile_regs_release();
        cb_push_back(17, 1);
    }

    cb_wait_front(16, 4);
    cb_wait_front(17, 1);
    reconfig_data_format(17, 17);
    mul_init(17, 17, true);
    pack_reconfig_data_format(18);

    // v^2 -> split hi/lo (push 2 tiles)
    cb_reserve_back(18, 2);
    tile_regs_acquire();
    mul_tiles(17, 17, 0, 0, 0);
    split_fp32_tile_to_bf16(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, 18); // v2_hi
    pack_tile(2, 18); // v2_lo
    tile_regs_release();
    cb_push_back(18, 2);

    // sum_k x_new[k]^2 -> split hi/lo (push 2 tiles if DO_CONTROLS)
    if constexpr (DO_CONTROLS) {
        reconfig_data_format(16, 16);
        mul_init(16, 16, true);
        cb_reserve_back(18, 2);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles(16, 16, k, k, 0);
        }
        split_fp32_tile_to_bf16(0, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, 18); // x2_hi
        pack_tile(2, 18); // x2_lo
        tile_regs_release();
        cb_push_back(18, 2);
    }

    cb_wait_front(6, 2); // ones_col24, ones_col25
    cb_wait_front(18, DO_CONTROLS ? 4 : 2);
    if constexpr (DO_CONTROLS) {
        cb_wait_front(5, 8);
    }

    // Hardware matmul maps in0 (CB 16/18, BF16) -> SrcB and in1 (CB 5/6, BFP8_B) -> SrcA
    reconfig_data_format(5, 16);
    matmul_init(16, 5);
    pack_reconfig_data_format(19);
    tile_regs_acquire();

    if constexpr (DO_CONTROLS) {
        for (uint32_t k = 0; k < 4; ++k) {
            matmul_tiles(16, 5, k, 2u * k, 0);      // x_new[k] @ hc_fn_hi[k]
            matmul_tiles(16, 5, k, 2u * k + 1u, 0); // x_new[k] @ hc_fn_lo[k]
        }
    }
    // ss_v into col 24
    matmul_tiles(18, 6, 0, 0, 0); // v2_hi @ ones_col24
    matmul_tiles(18, 6, 1, 0, 0); // v2_lo @ ones_col24
    // ss_x into col 25
    if constexpr (DO_CONTROLS) {
        matmul_tiles(18, 6, 2, 1, 0); // x2_hi @ ones_col25
        matmul_tiles(18, 6, 3, 1, 0); // x2_lo @ ones_col25
    }

    tile_regs_commit();
    cb_reserve_back(19, 1);
    tile_regs_wait();
    pack_tile(0, 19);
    tile_regs_release();
    cb_push_back(19, 1);

    cb_pop_front(6, 2);
    cb_pop_front(18, DO_CONTROLS ? 4 : 2);
    if constexpr (DO_CONTROLS) {
        cb_pop_front(5, 8);
    }

    // Wait for writer to supply inv_rms_v (hi, lo) in CB 7 and reader's norm_w in CB 2.
    cb_wait_front(7, 2);
    cb_wait_front(2, 1);

    tile_regs_acquire();
    // dst[0] = v * inv_rms_v_hi, dst[2] = v * inv_rms_v_lo (no FPU acc_to_dest)
    reconfig_data_format(17, 7);
    mul_bcast_cols_init(17, 7, false);
    mul_tiles_bcast_cols(17, 7, 0, 0, 0);
    mul_tiles_bcast_cols(17, 7, 0, 1, 2);
    // dst[1] = norm_w (exact FP32 via UnpackToDestFp32)
    reconfig_data_format_srca(2);
    copy_init(2);
    copy_tile(2, 0, 1);
    // dst[0] = (dst[0] + dst[2]) * dst[1] in exact FP32 SFPU
    add2_mul_tiles(0, 2, 1, 0);
    tile_regs_commit();

    pack_reconfig_data_format(20);
    cb_reserve_back(20, 1);
    tile_regs_wait();
    pack_tile(0, 20);
    tile_regs_release();
    cb_push_back(20, 1);
#ifdef DSV_PAIR
    // For unpermuted input, the just-packed BF16 tile remains live until
    // the writer obtains CB24. For MoE, the writer permutes into CB10.
    constexpr unsigned act = TO_MOE ? 10 : 20;
    reconfig_data_format_srca(act);
    copy_init(act);
    pack_reconfig_data_format(24);
    cb_wait_front(act, 1);
    tile_regs_acquire();
    copy_tile(act, 0, 0);
    tile_regs_commit();
    cb_reserve_back(24, 1);
    tile_regs_wait();
    pack_tile(0, 24);
    tile_regs_release();
    cb_push_back(24, 1);
    if constexpr (TO_MOE)
        cb_pop_front(10, 1);
#endif

    cb_pop_front(7, 2);
    cb_pop_front(2, 1);
    cb_pop_front(17, 1);

    if constexpr (SAVE_TAP) {
        reconfig_data_format_srca(16);
        copy_init(16);
        pack_reconfig_data_format(22);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k)
            copy_tile(16, k, k);
        mean4_tiles();
        tile_regs_commit();
        cb_reserve_back(22, 1);
        tile_regs_wait();
        pack_tile(0, 22);
        tile_regs_release();
        cb_push_back(22, 1);
    }

    // This work can overlap the TP8 column multicast.
    pack_reconfig_data_format(21);
    if constexpr (DO_CONTROLS && PROJECT_RES) {
        // x_proj[k] = sum_{t=0..3} h_res[t, k] * x_new[t]  (h_res[t, k] = mix[8 + 4*t + k])
        reconfig_data_format(16, 7);
        mul_bcast_cols_init(16, 7, false);
        for (uint32_t k = 0; k < (SPLIT ? 2u : 4u); ++k) {
            cb_reserve_back(21, 1);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) {
                cb_wait_front(7, 2);
                mul_tiles_bcast_cols(16, 7, t, 0, 1);
                mul_tiles_bcast_cols(16, 7, t, 1, 2);
                if (t == 0)
                    sum2_tiles(0, 1, 2);
                else
                    acc2_tiles(0, 1, 2);
                cb_pop_front(7, 2);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 21);
            tile_regs_release();
            cb_push_back(21, 1);
        }
    } else {
        // Save x_new directly as FP32 tiles (e.g. before Engram L1/L14 or Final Norm)
        cb_reserve_back(21, 4);
        reconfig_data_format_srca(16);
        copy_init(16);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k)
            copy_tile(16, k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k)
            pack_tile(k, 21);
        tile_regs_release();
        cb_push_back(21, 4);
    }
    cb_pop_front(16, 4);
}
