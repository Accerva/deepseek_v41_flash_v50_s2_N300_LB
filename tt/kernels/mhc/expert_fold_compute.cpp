// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 0, 16);
    for (uint32_t sub = 0; sub < 2u; ++sub) {
        copy_init(0);
        tile_regs_acquire();
        cb_wait_front(0, 4);
        for (uint32_t i = 0; i < 4u; ++i)
            copy_tile(0, i, i);
        cb_pop_front(0, 4);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
