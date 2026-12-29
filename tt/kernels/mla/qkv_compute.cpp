// SPDX-License-Identifier: Apache-2.0
// P1.2b 28-Core 4-Way K-Split QKV Compute (Full-DEST FP32 acc over K_SUB=40; owner sums 3 helper partials in SFPU!).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif

#ifdef TRISC_MATH
inline void sfpu_acc3_qkv_impl() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < 32u; ++i) {
        sfpi::vFloat acc = sfpi::dst_reg[i];
        acc += sfpi::vFloat(sfpi::dst_reg[32u + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[64u + i]);
        acc += sfpi::vFloat(sfpi::dst_reg[96u + i]);
        sfpi::dst_reg[i] = acc;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t K_SUB = get_compile_time_arg_val(0);    // 40
    constexpr uint32_t IS_OWNER = get_compile_time_arg_val(1); // 1 on cores 0..6, 0 on helpers

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    if constexpr (IS_OWNER) {
        MATH((ckernel::sfpu::_init_sfpu_config_reg()));
    }
    matmul_block_init(0, 1, 0, 1, 1, 1);

    tile_regs_acquire();
    for (uint32_t k = 0; k < K_SUB; k += 8u) {
        cb_wait_front(0, 8);
        cb_wait_front(1, 8);
        for (uint32_t i = 0; i < 8u; ++i) {
            matmul_block(0, 1, i, i, 0, 0, 1, 1, 1);
        }
        cb_pop_front(1, 8);
        cb_pop_front(0, 8);
    }

    if constexpr (IS_OWNER) {
        // Wait for 3 helper FP32 partials in CB 2 (UnpackToDestFp32), add in exact FP32 SFPU!
        cb_wait_front(2, 3);
        reconfig_data_format_srca(1, 2);
        copy_init(2);
        copy_tile(2, 0, 1);
        copy_tile(2, 1, 2);
        copy_tile(2, 2, 3);
        MATH((sfpu_acc3_qkv_impl()));
        cb_pop_front(2, 3);
    }

    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
