// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"

void kernel_main() {
    constexpr bool WRITE_RM = get_compile_time_arg_val(0);
    static_assert(get_compile_time_arg_val(1) == 1);
    compute_kernel_hw_startup(2, 17);
    copy_init(2);
    cb_wait_front(2, 20);
    for (unsigned b = 0; b < 5; ++b) {
        cb_reserve_back(17, 4);
        tile_regs_acquire();
        for (unsigned j = 0; j < 4; ++j)
            copy_tile(2, b * 4 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned j = 0; j < 4; ++j)
            pack_tile(j, 17);
        tile_regs_release();
        cb_push_back(17, 4);
    }
    if constexpr (WRITE_RM) {
        // Reuse the same 21.25 KiB BFP8_B input, avoiding a 40 KiB BF16
        // loopback and five read barriers on the AG receiver.
        pack_reconfig_data_format(16);
        pack_untilize_init<4, 20>(2, 16);
        cb_reserve_back(16, 20);
        for (unsigned b = 0; b < 5; ++b) {
            pack_untilize_block<4, 20>(2, 1, 16, b);
            cb_pop_front(2, 4);
        }
        cb_push_back(16, 20);
    } else {
        cb_pop_front(2, 20);
    }
}
