// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t BLKS_PART = get_compile_time_arg_val(0); // multiple of 4
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    relu_tile_init();
    cb_wait_front(0, 5);

    for (uint32_t i = 0; i < BLKS_PART; i += 4u) {
        cb_wait_front(1, 16);
        reconfig_data_format_srca(1); // SrcA = CB 1 (BFP8_B)
        matmul_init(0, 1);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4u; ++b) {
            for (uint32_t k = 0; k < 4u; ++k) {
                matmul_tiles(0, 1, k, b * 4u + k, b);
            }
            relu_tile(b);
        }
        cb_pop_front(1, 16);
        tile_regs_commit();
        cb_reserve_back(24, 4);
        tile_regs_wait();
        pack_block(0, 24, 4);
        tile_regs_release();
        cb_push_back(24, 4);

        cb_wait_front(24, 4);
        reconfig_data_format_srca(24); // SrcA = CB 24 (BF16)
        matmul_init(0, 24);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4u; ++b) {
            matmul_tiles(0, 24, 4, b, b);
        }
        cb_pop_front(24, 4);
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        pack_block(0, 16, 4);
        tile_regs_release();
        cb_push_back(16, 4);
    }
    cb_pop_front(0, 5);
}
