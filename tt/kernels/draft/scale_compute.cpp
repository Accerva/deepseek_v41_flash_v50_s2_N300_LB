// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

// Mirror the interleaved HiFi4 RMS boundaries. Square and normalized
// intermediates are packed as FP32 with normal Src unpack before gamma.
void kernel_main() {
    constexpr unsigned qtiles = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 0, 17);
    mul_init(0, 0, false);
    cb_wait_front(0, 7);
    cb_reserve_back(17, 7);
    for (unsigned start = 0; start < 7; start += 4) {
        const unsigned n = start ? 3 : 4;
        tile_regs_acquire();
        for (unsigned j = 0; j < n; ++j)
            mul_tiles(0, 0, start + j, start + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned j = 0; j < n; ++j)
            pack_tile<true>(j, 17, start + j);
        tile_regs_release();
    }
    cb_push_back(17, 7);
    cb_wait_front(2, 2);
    cb_wait_front(1, 7);
    cb_reserve_back(16, 7);
    for (unsigned start = 0; start < 7; start += 4) {
        const unsigned n = start ? 3 : 4;
        reconfig_data_format(0, 2);
        mul_bcast_cols_init(0, 2);
        pack_reconfig_data_format(18);
        tile_regs_acquire();
        for (unsigned j = 0; j < n; ++j)
            mul_tiles_bcast_cols(0, 2, start + j, start + j < qtiles ? 0 : 1, j);
        tile_regs_commit();
        cb_reserve_back(18, 4);
        tile_regs_wait();
        for (unsigned j = 0; j < n; ++j)
            pack_tile<true>(j, 18, j);
        tile_regs_release();
        cb_push_back(18, 4);
        cb_wait_front(18, 4);
        reconfig_data_format(18, 1);
        mul_bcast_rows_init(18, 1);
        pack_reconfig_data_format(16);
        tile_regs_acquire();
        for (unsigned j = 0; j < n; ++j)
            mul_tiles_bcast_rows(18, 1, j, start + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (unsigned j = 0; j < n; ++j)
            pack_tile<true>(j, 16, start + j);
        tile_regs_release();
        cb_pop_front(18, 4);
    }
    cb_push_back(16, 7);
    cb_pop_front(0, 7);
    cb_pop_front(1, 7);
    cb_pop_front(2, 2);
}
