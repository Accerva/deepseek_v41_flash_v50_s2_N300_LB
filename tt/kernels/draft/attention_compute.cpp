// SPDX-License-Identifier: Apache-2.0
// plus a single partial block containing all five provisional keys.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#endif
void kernel_main() {
    constexpr unsigned N_KV = 5;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));

    // ==================== STAGE 1: Full-DEST QK (* 512^-0.5) -> L1 CB 17 (FP32) ====================
    matmul_init(0, 1, 1); // transpose_b = 1
    pack_reconfig_data_format(17);
    cb_wait_front(0, 16);
    for (uint32_t j = 0; j < N_KV; j += 4u) {
        const unsigned take = j + 4 <= N_KV ? 4 : N_KV - j;
        cb_wait_front(1, (j + take) * 16u);
        tile_regs_acquire();
        if (j > 0) {
            matmul_init(0, 1, 1);
        }
        for (uint32_t u = 0; u < 16u; ++u) {
            for (uint32_t v = 0; v < take; ++v) {
                matmul_tiles(0, 1, u, (j + v) * 16u + u, v);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t v = 0; v < take; ++v) {
            mul_unary_tile(v, 0x3d3504f3u); // * 512^-0.5
        }
        tile_regs_commit();
        cb_reserve_back(17, take);
        tile_regs_wait();
        pack_block(0, 17, take);
        tile_regs_release();
        cb_push_back(17, take);
    }
    cb_pop_front(0, 16);

    cb_pop_front(1, 80);
}
