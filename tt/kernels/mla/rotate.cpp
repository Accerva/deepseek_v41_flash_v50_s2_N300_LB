// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"

// K=64, same two-tile product as the native HiFi4 rotary matrix.
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    cb_wait_front(0, 2);
    cb_wait_front(1, 4);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 2; k++)
        for (uint32_t v = 0; v < 2; v++)
            matmul_tiles(0, 1, k, k * 2 + v, v);
    tile_regs_commit();
    cb_reserve_back(16, 2);
    tile_regs_wait();
    pack_tile(0, 16);
    pack_tile(1, 16);
    tile_regs_release();
    cb_push_back(16, 2);
    cb_pop_front(0, 2);
    cb_pop_front(1, 4);
}
