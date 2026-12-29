// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    for (unsigned t = 0; t < 4; t++) {
        cb_wait_front(0, 2);
        if (t < 2)
            cb_wait_front(1, 4 * (1 + t));
        tile_regs_acquire();
        for (unsigned k = 0; k < 2; k++)
            for (unsigned v = 0; v < 2; v++)
                matmul_tiles(0, 1, k, 4 * (t % 2) + 2 * k + v, v);
        tile_regs_commit();
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
        cb_pop_front(0, 2);
    }
    cb_pop_front(1, 8);
}
