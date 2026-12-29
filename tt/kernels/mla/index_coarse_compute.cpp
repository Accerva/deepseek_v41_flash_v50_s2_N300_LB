// SPDX-License-Identifier: Apache-2.0
// Computes S_coarse(b) = sum_h w_h * ReLU(q_h . c_b + alpha * |q_h| . r_b) directly on Wormhole FPU!
// CB 0: [Q(0..3), alpha*|Q|(4..7), w(8)] BF16; CB 1: [C_b(0..3), R_b(4..7)] BFP8_B.
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t S_PART = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    relu_tile_init();
    cb_wait_front(0, 9);

    for (uint32_t i = 0; i < S_PART; ++i) {
        cb_wait_front(1, 8);
        reconfig_data_format_srca(1); // SrcA = CB 1 (BFP8_B)
        matmul_init(0, 1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 8u; ++k) {
            matmul_tiles(0, 1, k, k, 0); // Q @ C_b + (alpha*|Q|) @ R_b in ONE FP32 DEST!
        }
        cb_pop_front(1, 8);
        relu_tile(0);
        tile_regs_commit();
        cb_reserve_back(24, 1);
        tile_regs_wait();
        pack_tile(0, 24);
        tile_regs_release();
        cb_push_back(24, 1);

        cb_wait_front(24, 1);
        reconfig_data_format_srca(24); // SrcA = CB 24 (BF16)
        matmul_init(0, 24);
        tile_regs_acquire();
        matmul_tiles(0, 24, 8, 0, 0); // w @ ReLU(...)
        cb_pop_front(24, 1);
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    cb_pop_front(0, 9);
}
