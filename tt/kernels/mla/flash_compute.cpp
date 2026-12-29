// SPDX-License-Identifier: Apache-2.0
// P1.4 Fused FlashAttention Compute (Cores 0..n-1, TRISC):
// Single fused op: Full-DEST QK (* 512^-0.5) -> L1 Exact FP32 Hardware SFPU Softmax (with causal mask + sink)
//                  -> BF16 Probs in L1 -> Full-DEST AV -> BF16 V out!
// Eliminates ALL DRAM traffic for scores/probs AND eliminates built-in tt.softmax completely!
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

#ifdef TRISC_MATH
// Only the 8 live vFloats covering rows 0..7 across Face 0 (0..3) and Face 1 (8..11)!
static constexpr uint32_t LIVE_V[8] = {0, 1, 2, 3, 8, 9, 10, 11};

// dst[0] = exp(dst[0] - dst[1]); dst[3] += dst[0]  (only live rows 0..7 -> 4x faster SFPU!)
// Safely clamps x < -87.5f before _sfpu_exp_accurate_ so causal masks (-1.48e20) produce exact 0.0f!
template <bool INIT_SUM> inline void sfpu_exp_acc_live8_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        vFloat x = vFloat(dst_reg[i]) - vFloat(dst_reg[32u + i]);
        v_if(x < -87.5f) { x = -88.0f; }
        v_endif;
        vFloat p = _sfpu_exp_accurate_<true>(x);
        vFloat diff = vFloat(dst_reg[i]) - vFloat(dst_reg[32u + i]);
        v_if(diff < -87.5f) { p = 0.0f; }
        v_endif;
        dst_reg[i] = p;
        if constexpr (INIT_SUM) {
            dst_reg[96u + i] = p;
        } else {
            dst_reg[96u + i] = vFloat(dst_reg[96u + i]) + p;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// Add exp(sink - max) into col 0 of dst[3] (only Face 0 even cols idx 0 & 2 -> col 0 is in lanes!)
// sink_tile has sink[r] in col 0 and -1e9 (clamped -> exact 0.0f) in cols 1..31, so exp(sink - max) adds ONLY to col 0!
inline void sfpu_add_sink_exp_and_split_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    // Only idx 0 (rows 0..3 even cols) and idx 2 (rows 4..7 even cols) contain col 0!
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 2u; // 0 and 2
        vFloat x = vFloat(dst_reg[i]) - vFloat(dst_reg[32u + i]);
        v_if(x < -87.5f) { x = -88.0f; }
        v_endif;
        vFloat es = _sfpu_exp_accurate_<true>(x);
        vFloat diff = vFloat(dst_reg[i]) - vFloat(dst_reg[32u + i]);
        v_if(diff < -87.5f) { es = 0.0f; }
        v_endif;
        dst_reg[96u + i] = vFloat(dst_reg[96u + i]) + es;
    }
    // Split dst[3] (sum_tile) into hi (dst[0]) and lo (dst[1]) across all 8 live vFloats, zeroing dead rows!
    vFloat z = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) {
        dst_reg[i] = z;
        dst_reg[32u + i] = z;
    }
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        vFloat v = dst_reg[96u + i];
        vFloat hi = convert<vFloat16b>(v, RoundMode::Nearest);
        vFloat lo = convert<vFloat16b>(v - hi, RoundMode::Nearest);
        dst_reg[i] = hi;
        dst_reg[32u + i] = lo;
    }
    _llk_math_eltwise_sfpu_done_();
}

// dst[0] = 1.0f / dst[0] on idx 0 & 2 (col 0 of rows 0..7)
inline void sfpu_recip_col0_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    sfpu_reciprocal_init<false, false>();
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 2u;
        dst_reg[i] = sfpu_reciprocal_iter<2>(vFloat(dst_reg[i]));
    }
    _llk_math_eltwise_sfpu_done_();
}

// dst[0] = dst[0] * dst[1] on live rows 0..7 (zero dead rows 8..31 cleanly for AV matmul!)
inline void sfpu_mul_live8_zero_dead_impl() {
    using namespace sfpi;
    _llk_math_eltwise_sfpu_start_(0);
    vFloat z = 0.0f;
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        dst_reg[i] = vFloat(dst_reg[i]) * vFloat(dst_reg[32u + i]);
    }
    // Zero rows 8..15 (idx 4..7, 12..15) and rows 16..31 (idx 16..31)
    for (uint32_t i = 4u; i < 8u; ++i) {
        dst_reg[i] = z;
        dst_reg[8u + i] = z;
    }
    for (uint32_t i = 16u; i < 32u; ++i) {
        dst_reg[i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t N_KV = get_compile_time_arg_val(0); // 4 (local) or 20 (index)

    // CBs:
    //  0: Q (16 BF16)
    //  1: KV in b.pool (N_KV * 16 BF16, sharded)
    //  3: probs_bf16 (N_KV BF16)
    //  6: ones_col0 (1 BFP8_B)
    // 16: V_out (8 BF16)
    // 17: scores_fp32 (N_KV FP32, UnpackToDestFp32) -> written by QK, masked in-place by BRISC!
    // 18: exp_fp32 (N_KV FP32, UnpackToDestFp32)
    // 20: max_tile (1 FP32, UnpackToDestFp32) + sink_tile (1 FP32, UnpackToDestFp32) = depth 2
    // 22: sum_hilo (2 BF16)
    // 23: inv_sum_col0 (1 FP32) -> BRISC broadcasts col 0 -> CB 24 (1 FP32, UnpackToDestFp32)
    // 24: inv_sum_tile (1 FP32, UnpackToDestFp32)

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    // ==================== STAGE 1: Full-DEST QK (* 512^-0.5) -> L1 CB 17 (FP32) ====================
    matmul_init(0, 1, 1); // transpose_b = 1
    pack_reconfig_data_format(17);
    cb_wait_front(0, 16);
    for (uint32_t j = 0; j < N_KV; j += 4u) {
        cb_wait_front(1, (j + 4u) * 16u);
        tile_regs_acquire();
        if (j > 0) {
            matmul_init(0, 1, 1);
        }
        for (uint32_t u = 0; u < 16u; ++u) {
            for (uint32_t v = 0; v < 4u; ++v) {
                matmul_tiles(0, 1, u, (j + v) * 16u + u, v);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t v = 0; v < 4u; ++v) {
            mul_unary_tile(v, 0x3d3504f3u); // * 512^-0.5
        }
        tile_regs_commit();
        cb_reserve_back(17, 4);
        tile_regs_wait();
        pack_block(0, 17, 4);
        tile_regs_release();
        cb_push_back(17, 4);
    }
    cb_pop_front(0, 16);

    // ==================== STAGE 2: Exact FP32 Hardware SFPU Softmax in L1 ====================
    // Wait for BRISC to finish causal masking CB 17 in-place and provide [max_tile, sink_tile] in CB 20!
    cb_wait_front(20, 2);
    cb_wait_front(17, N_KV);

    // Pass 2A: Overwrite CB 17 IN-PLACE with exp_fp32[j] = exp(score[j] - max) (eliminates 80 KB CB 18!)
    // and accumulate sum_tile in CB 19 (depth 1, TRISC-private) via hardware FP32 L1 acc!
    reconfig_data_format_srca(17);
    copy_init(17);
    for (uint32_t j = 0; j < N_KV; ++j) {
        tile_regs_acquire();
        copy_tile(17, 0, 0);
        copy_tile(20, 0, 1);                     // max_tile
        cb_pop_front(17, 1);                     // frees slot j on UNPACK so PACK can safely write exp[j] in-place!
        MATH((sfpu_exp_acc_live8_impl<true>())); // dst[0] = dst[3] = exp(s - max)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(17);
        pack_reconfig_l1_acc(0);
        cb_reserve_back(17, 1);
        pack_tile(0, 17); // push exp[j] into freed slot j of CB 17!
        cb_push_back(17, 1);
        // Accumulate dst[3] into TRISC-private CB 19 (depth 1, always slot 0) via hardware FP32 L1 acc!
        pack_reconfig_data_format(19);
        cb_reserve_back(19, 1);
        pack_reconfig_l1_acc(j != 0);
        pack_tile(3, 19);
        tile_regs_release();
        cb_push_back(19, 1);
        if (j + 1u < N_KV) {
            cb_wait_front(19, 1);
            cb_pop_front(19, 1);
        }
    }
    pack_reconfig_l1_acc(0);

    // Add exp(sink - max) to sum_tile (CB 19) and split sum_tile -> hi/lo BF16 in CB 22
    cb_wait_front(19, 1);
    tile_regs_acquire();
    copy_tile(20, 1, 0); // sink_tile
    copy_tile(20, 0, 1); // max_tile
    copy_tile(19, 0, 3); // sum_tile
    MATH((sfpu_add_sink_exp_and_split_impl()));
    tile_regs_commit();
    pack_reconfig_data_format(22);
    cb_reserve_back(22, 2);
    tile_regs_wait();
    pack_tile(0, 22); // sum_hi
    pack_tile(1, 22); // sum_lo
    tile_regs_release();
    cb_push_back(22, 2);
    cb_pop_front(19, 1);
    cb_pop_front(20, 2);

    // Horizontal sum of sum_tile cols 0..31 via HiFi4 matmul with ones_col0 (CB 6) + SFPU recip -> CB 23
    cb_wait_front(22, 2);
    cb_wait_front(6, 1);
    reconfig_data_format(6, 22); // SrcA=CB 6 (BFP8_B), SrcB=CB 22 (BF16)
    matmul_init(22, 6, 0);
    tile_regs_acquire();
    matmul_tiles(22, 6, 0, 0, 0);
    matmul_tiles(22, 6, 1, 0, 0);
    MATH((sfpu_recip_col0_impl()));
    tile_regs_commit();
    pack_reconfig_data_format(23);
    cb_reserve_back(23, 1);
    tile_regs_wait();
    pack_tile(0, 23); // col 0 has exact FP32 inv_sum[0..7]!
    tile_regs_release();
    cb_push_back(23, 1);
    cb_pop_front(22, 2);
    cb_pop_front(6, 1);

    // Pass 2B: Wait for BRISC to broadcast col 0 -> inv_sum_tile (CB 24), then probs[j] = bf16(exp[j] * inv_sum) -> CB
    // 3!
    cb_wait_front(24, 1);
    cb_wait_front(17, N_KV);
    reconfig_data_format_srca(17);
    copy_init(17);
    pack_reconfig_data_format(3);
    cb_reserve_back(3, N_KV);
    for (uint32_t j = 0; j < N_KV; ++j) {
        tile_regs_acquire();
        copy_tile(17, j, 0);
        copy_tile(24, 0, 1);
        MATH((sfpu_mul_live8_zero_dead_impl()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 3); // exact BF16 probs[j] with rows 8..31 zeroed!
        tile_regs_release();
    }
    cb_push_back(3, N_KV);
    cb_pop_front(17, N_KV);
    cb_pop_front(24, 1);

    // ==================== STAGE 3: Full-DEST AV (CB 3 @ CB 1 b.pool) -> CB 16 (BF16) ====================
    cb_wait_front(3, N_KV);
    reconfig_data_format(1, 3); // SrcA=CB 1 (BF16 KV), SrcB=CB 3 (BF16 probs)
    matmul_init(3, 1, 0);
    pack_reconfig_data_format(16);
    for (uint32_t j = 0; j < 16u; j += 4u) {
        tile_regs_acquire();
        for (uint32_t u = 0; u < N_KV; ++u) {
            for (uint32_t v = 0; v < 4u; ++v) {
                matmul_tiles(3, 1, u, u * 16u + j + v, v);
            }
        }
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        pack_block(0, 16, 4);
        tile_regs_release();
        cb_push_back(16, 4);
    }
    cb_pop_front(3, N_KV);
    cb_pop_front(1, N_KV * 16u);
}
