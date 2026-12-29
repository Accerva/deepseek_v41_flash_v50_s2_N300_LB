// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"

// One group for BF16 -> BFP8_B and five groups for the reverse direction.

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    for (unsigned group = 0; group < get_compile_time_arg_val(0); ++group) {
        cb_wait_front(0, 3);
        cb_reserve_back(16, 3);
        tile_regs_acquire();
        for (unsigned j = 0; j < 3; ++j)
            copy_tile(0, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned j = 0; j < 3; ++j)
            pack_tile(j, 16);
        tile_regs_release();
        cb_push_back(16, 3);
        cb_pop_front(0, 3);
    }
}
