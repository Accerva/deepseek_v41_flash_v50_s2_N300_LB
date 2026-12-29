// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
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
static constexpr uint32_t LIVE_V[8] = {0, 1, 2, 3, 8, 9, 10, 11};

// Ultra-fast 2-tile batched SFPU exp using `_sfpu_exp_21f_bf16_<true>` (3x faster than fp32_accurate!)
inline void sfpu_exp_fast_batch2_live8_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        vFloat d0 = vFloat(dst_reg[i]) - vFloat(dst_reg[64u + i]);
        vFloat p0 = _sfpu_exp_21f_bf16_<true>(d0);
        dst_reg[i] = p0;
        dst_reg[96u + i] = p0;
    }
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        vFloat d1 = vFloat(dst_reg[32u + i]) - vFloat(dst_reg[64u + i]);
        vFloat p1 = _sfpu_exp_21f_bf16_<true>(d1);
        dst_reg[32u + i] = p1;
        dst_reg[96u + i] = vFloat(dst_reg[96u + i]) + p1;
    }
    _llk_math_eltwise_sfpu_done_();
}

template <bool ADD_SINK> inline void sfpu_sum_split_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (ADD_SINK) {
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = k * 2u;
            vFloat x = vFloat(dst_reg[i]) - vFloat(dst_reg[32u + i]);
            dst_reg[96u + i] = vFloat(dst_reg[96u + i]) + _sfpu_exp_21f_bf16_<true>(x);
        }
    }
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

inline void sfpu_global_scales_col0_impl() {
    using namespace sfpi;
    using namespace ckernel::sfpu;
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 2u;
        vFloat m0 = dst_reg[i];
        vFloat m1 = dst_reg[32u + i];
        vFloat mx = m0;
        v_if(m1 > m0) { mx = m1; }
        v_endif;
        dst_reg[i] = m0 - mx;
        dst_reg[32u + i] = m1 - mx;
    }
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 2u;
        dst_reg[i] = _sfpu_exp_21f_bf16_<true>(vFloat(dst_reg[i]));
        dst_reg[32u + i] = _sfpu_exp_21f_bf16_<true>(vFloat(dst_reg[32u + i]));
    }
    sfpu_reciprocal_init<false, false>();
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 2u;
        vFloat e0 = dst_reg[i];
        vFloat e1 = dst_reg[32u + i];
        vFloat inv = sfpu_reciprocal_iter<2>(vFloat(dst_reg[64u + i]) * e0 + vFloat(dst_reg[96u + i]) * e1);
        dst_reg[i] = e0 * inv;
        dst_reg[32u + i] = e1 * inv;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void sfpu_mul_batch_live8_impl(uint32_t n_tiles) {
    using namespace sfpi;
    _llk_math_eltwise_sfpu_start_(0);
    vFloat z = 0.0f;
    for (uint32_t t = 0; t < n_tiles; ++t) {
        const uint32_t base = t * 32u;
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t i = LIVE_V[k];
            dst_reg[base + i] = vFloat(dst_reg[base + i]) * vFloat(dst_reg[96u + i]);
        }
        for (uint32_t i = 4u; i < 8u; ++i) {
            dst_reg[base + i] = z;
            dst_reg[base + 8u + i] = z;
        }
        for (uint32_t i = 16u; i < 32u; ++i) {
            dst_reg[base + i] = z;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void sfpu_add_pair_live8_impl() {
    using namespace sfpi;
    _llk_math_eltwise_sfpu_start_(0);
    vFloat z = 0.0f;
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t i = LIVE_V[k];
        dst_reg[i] = vFloat(dst_reg[i]) + vFloat(dst_reg[64u + i]);
        dst_reg[32u + i] = vFloat(dst_reg[32u + i]) + vFloat(dst_reg[96u + i]);
    }
    for (uint32_t i = 4u; i < 8u; ++i) {
        dst_reg[i] = z;
        dst_reg[8u + i] = z;
        dst_reg[32u + i] = z;
        dst_reg[40u + i] = z;
    }
    for (uint32_t i = 16u; i < 32u; ++i) {
        dst_reg[i] = z;
        dst_reg[32u + i] = z;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t IS_PRIMARY = get_compile_time_arg_val(0);
    constexpr uint32_t N_WIN = get_compile_time_arg_val(1);  // 4 or 0
    constexpr uint32_t N_COMP = get_compile_time_arg_val(2); // 0, 4, or 12
    constexpr uint32_t N_TOT = N_WIN + N_COMP;               // 4, 8, or 12

    if constexpr (IS_PRIMARY == 0u) {
        uint32_t active = 0;
        UNPACK(active = mailbox_read(ckernel::ThreadId::BriscThreadId);)
        MATH(active = mailbox_read(ckernel::ThreadId::BriscThreadId);)
        PACK(active = mailbox_read(ckernel::ThreadId::BriscThreadId);)
        if (!active) {
            cb_wait_front(0, 16);
            cb_pop_front(0, 16);
            cb_wait_front(6, 1);
            cb_pop_front(6, 1);
            return;
        }
    }

    if constexpr (IS_PRIMARY == 1u) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 4, 17);
    }
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    // ==================== STAGE 1: Full-DEST QK (* 512^-0.5) -> CB 17 (FP32) ====================
    cb_wait_front(0, 16);

    if constexpr (N_WIN > 0u) {
        matmul_init(0, 1, 1);
        pack_reconfig_data_format(17);
        tile_regs_acquire();
        for (uint32_t v = 0; v < 4u; ++v) {
            cb_wait_front(1, 16u * (v + 1u));
            for (uint32_t u = 0; u < 16u; ++u)
                matmul_tiles(0, 1, u, v * 16u + u, v);
        }
        binop_with_scalar_tile_init();
        for (uint32_t v = 0; v < 4u; ++v)
            mul_unary_tile(v, 0x3d3504f3u);
        tile_regs_commit();
        cb_reserve_back(17, 4);
        tile_regs_wait();
        pack_block(0, 17, 4);
        tile_regs_release();
        cb_push_back(17, 4);
    }

    if constexpr (N_COMP > 0u) {
        reconfig_data_format(4, 0);
        matmul_init(0, 4, 1);
        pack_reconfig_data_format(17);
        for (uint32_t j = 0; j < N_COMP; j += 4u) {
            const uint32_t grp = (j + 4u <= N_COMP) ? 4u : (N_COMP - j);
            cb_wait_front(4, (j + grp) * 16u);
            tile_regs_acquire();
            if (j > 0u)
                matmul_init(0, 4, 1);
            for (uint32_t u = 0; u < 16u; ++u) {
                for (uint32_t v = 0; v < grp; ++v)
                    matmul_tiles(0, 4, u, (j + v) * 16u + u, v);
            }
            binop_with_scalar_tile_init();
            for (uint32_t v = 0; v < grp; ++v)
                mul_unary_tile(v, 0x3d3504f3u);
            tile_regs_commit();
            cb_reserve_back(17, grp);
            tile_regs_wait();
            pack_block(0, 17, grp);
            tile_regs_release();
            cb_push_back(17, grp);
        }
    }
    cb_pop_front(0, 16);

    // ==================== STAGE 2: Fast Batched SFPU Softmax + Pre-AV Global Scale ====================
    cb_wait_front(20, 2);
    cb_wait_front(17, N_TOT);

    reconfig_data_format_srca(17);
    copy_init(17);
    pack_reconfig_data_format(17);
    for (uint32_t j = 0; j < N_TOT; j += 2u) {
        tile_regs_acquire();
        copy_tile(17, 0, 0);
        copy_tile(17, 1, 1);
        copy_tile(20, 0, 2);
        cb_pop_front(17, 2);
        MATH((sfpu_exp_fast_batch2_live8_impl()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(0);
        cb_reserve_back(17, 2);
        pack_tile(0, 17);
        pack_tile(1, 17);
        cb_push_back(17, 2);

        cb_reserve_back(19, 1);
        pack_reconfig_l1_acc(j != 0u);
        pack_tile(3, 19);
        tile_regs_release();
        cb_push_back(19, 1);
        if (j + 2u < N_TOT) {
            cb_wait_front(19, 1);
            cb_pop_front(19, 1);
        }
    }
    pack_reconfig_l1_acc(0);

    cb_wait_front(19, 1);
    tile_regs_acquire();
    if constexpr (IS_PRIMARY == 1u) {
        copy_tile(20, 1, 0);
        copy_tile(20, 0, 1);
    }
    copy_tile(19, 0, 3);
    MATH((sfpu_sum_split_impl<IS_PRIMARY == 1u>()));
    tile_regs_commit();
    pack_reconfig_data_format(22);
    cb_reserve_back(22, 2);
    tile_regs_wait();
    pack_tile(0, 22);
    pack_tile(1, 22);
    tile_regs_release();
    cb_push_back(22, 2);
    cb_pop_front(19, 1);
    cb_pop_front(20, 2);

    cb_wait_front(22, 2);
    cb_wait_front(6, 1);
    reconfig_data_format(6, 22);
    matmul_init(22, 6, 0);
    tile_regs_acquire();
    matmul_tiles(22, 6, 0, 0, 0);
    matmul_tiles(22, 6, 1, 0, 0);
    if constexpr (IS_PRIMARY == 1u && N_COMP == 0u) {
        MATH((sfpu_recip_col0_impl()));
    }
    tile_regs_commit();
    pack_reconfig_data_format(23);
    cb_reserve_back(23, 1);
    tile_regs_wait();
    pack_tile(0, 23);
    tile_regs_release();
    cb_push_back(23, 1);
    cb_pop_front(22, 2);
    cb_pop_front(6, 1);

    if constexpr (IS_PRIMARY == 1u && N_COMP > 0u) {
        cb_wait_front(26, 4);
        reconfig_data_format_srca(26);
        copy_init(26);
        tile_regs_acquire();
        copy_tile(26, 0, 0);
        copy_tile(26, 1, 1);
        copy_tile(26, 2, 2);
        copy_tile(26, 3, 3);
        MATH((sfpu_global_scales_col0_impl()));
        tile_regs_commit();
        pack_reconfig_data_format(28);
        cb_reserve_back(28, 2);
        tile_regs_wait();
        pack_tile(0, 28);
        pack_tile(1, 28);
        tile_regs_release();
        cb_push_back(28, 2);
        cb_pop_front(26, 4);
    }

    cb_wait_front(24, 1);
    cb_wait_front(17, N_TOT);
    reconfig_data_format_srca(17);
    copy_init(17);
    pack_reconfig_data_format(3);
    cb_reserve_back(3, N_TOT);
    for (uint32_t j = 0; j < N_TOT; j += 3u) {
        const uint32_t grp = (j + 3u <= N_TOT) ? 3u : (N_TOT - j);
        tile_regs_acquire();
        for (uint32_t t = 0; t < grp; ++t)
            copy_tile(17, j + t, t);
        copy_tile(24, 0, 3);
        MATH((sfpu_mul_batch_live8_impl(grp)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < grp; ++t)
            pack_tile(t, 3);
        tile_regs_release();
    }
    cb_push_back(3, N_TOT);
    cb_pop_front(17, N_TOT);
    cb_pop_front(24, 1);

    // ==================== STAGE 3: Fused 4-Acquire AV + Zero-Copy BF16 FPU add_tiles Merge ====================
    cb_wait_front(3, N_TOT);

    if constexpr (IS_PRIMARY == 1u && N_COMP > 0u) {
        // 2-init AV_win (4 blocks) + AV_comp (6 blocks) -> BF16 CB 27 (32 KB, ZERO per-j reconfig stall!)
        reconfig_data_format(1, 3);
        matmul_init(3, 1, 0);
        pack_reconfig_data_format(27);
        pack_reconfig_l1_acc(0);
        for (uint32_t j = 0; j < 16u; j += 4u) {
            tile_regs_acquire();
            for (uint32_t u = 0; u < N_WIN; ++u) {
                for (uint32_t v = 0; v < 4u; ++v)
                    matmul_tiles(3, 1, u, u * 16u + j + v, v);
            }
            tile_regs_commit();
            cb_reserve_back(27, 4);
            tile_regs_wait();
            pack_block(0, 27, 4);
            tile_regs_release();
            cb_push_back(27, 4);
        }
        cb_wait_front(27, 16);
        cb_pop_front(27, 16);

        reconfig_data_format(4, 3);
        matmul_init(3, 4, 0);
        pack_reconfig_l1_acc(1);
        for (uint32_t j = 0; j < 16u; j += 4u) {
            tile_regs_acquire();
            for (uint32_t u = 0; u < N_COMP; ++u) {
                for (uint32_t v = 0; v < 4u; ++v)
                    matmul_tiles(3, 4, N_WIN + u, u * 16u + j + v, v);
            }
            tile_regs_commit();
            cb_reserve_back(27, 4);
            tile_regs_wait();
            pack_block(0, 27, 4);
            tile_regs_release();
            cb_push_back(27, 4);
        }
        pack_reconfig_l1_acc(0);

        // Wait zero-copy BF16 O_1 in CB 25 (written straight by Partner!) -> 4-acquire FPU add_tiles -> CB 16!
        cb_wait_front(27, 16);
        cb_wait_front(25, 16);
        reconfig_data_format(27, 25);
        add_init(27, 25, false);
        pack_reconfig_data_format(16);
        for (uint32_t j = 0; j < 16u; j += 4u) {
            tile_regs_acquire();
            for (uint32_t v = 0; v < 4u; ++v)
                add_tiles(27, 25, j + v, j + v, v);
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            pack_block(0, 16, 4);
            tile_regs_release();
            cb_push_back(16, 4);
        }
        cb_pop_front(25, 16);
        cb_pop_front(27, 16);
    } else if constexpr (IS_PRIMARY == 1u) {
        reconfig_data_format(1, 3);
        matmul_init(3, 1, 0);
        pack_reconfig_data_format(16);
        for (uint32_t j = 0; j < 16u; j += 4u) {
            tile_regs_acquire();
            for (uint32_t u = 0; u < N_WIN; ++u) {
                for (uint32_t v = 0; v < 4u; ++v)
                    matmul_tiles(3, 1, u, u * 16u + j + v, v);
            }
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            pack_block(0, 16, 4);
            tile_regs_release();
            cb_push_back(16, 4);
        }
    } else {
        reconfig_data_format(4, 3);
        matmul_init(3, 4, 0);
        pack_reconfig_data_format(16);
        for (uint32_t j = 0; j < 16u; j += 4u) {
            tile_regs_acquire();
            for (uint32_t u = 0; u < N_COMP; ++u) {
                for (uint32_t v = 0; v < 4u; ++v)
                    matmul_tiles(3, 4, u, u * 16u + j + v, v);
            }
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            pack_block(0, 16, 4);
            tile_regs_release();
            cb_push_back(16, 4);
        }
    }

    cb_pop_front(3, N_TOT);
    if constexpr (N_WIN > 0u)
        cb_pop_front(1, 64);
    if constexpr (N_COMP > 0u)
        cb_pop_front(4, N_COMP * 16u);
}
