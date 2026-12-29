// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_binary_sfpu.h"

// Finish the two FP32 accumulators before the first BF16 pack.
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 2, 16);
    copy_init(2);
    tile_regs_acquire();
    cb_wait_front(2, 8);
    for (uint32_t side = 0; side < 2; side++) {
        // Keep the gate in register 0 when reducing the up projection.
        copy_tile(2, 4 * side, side);
        for (uint32_t j = 1; j < 4; j++) {
            copy_tile(2, 4 * side + j, 2);
            add_binary_tile_init();
            add_binary_tile(side, 2, side);
        }
    }
    cb_pop_front(2, 8);
    clamp_tile_init();
    clamp_tile(0, 0xff800000, 0x41200000);
    clamp_tile(1, 0xc1200000, 0x41200000);
    silu_tile_init();
    silu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
