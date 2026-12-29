// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 160; k += 8) {
        cb_wait_front(0, 8);
        cb_wait_front(1, 16);
        for (uint32_t j = 0; j < 8; j++) {
            matmul_tiles(0, 1, j, j * 2, 0);
            matmul_tiles(0, 1, j, j * 2 + 1, 1);
        }
        cb_pop_front(0, 8);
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
