// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
// Keep both FP32 tiles in DEST across all 32 input tiles. Send the
// crossing pair before consuming the local half of the same column.
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, 2, 1, 4);
    for (unsigned t = 0; t < 2; t++) {
        tile_regs_acquire();
        for (unsigned k = 0; k < 32; k += 8) {
            if (!t)
                cb_wait_front(0, k + 8);
            cb_wait_front(1, 16);
            for (unsigned j = 0; j < 8; j++)
                matmul_block(0, 1, k + j, 2 * j, 0, 0, 2, 1, 4);
            cb_pop_front(1, 16);
        }
        tile_regs_commit();
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }
    cb_pop_front(0, 32);
}
