// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    uint32_t count = 0;
    UNPACK(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    MATH(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    PACK(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    for (uint32_t lane = 0; lane < 4; ++lane) {
        const uint32_t size = (count >> (8 * lane)) & 255;
        tile_regs_acquire();
        {
            cb_wait_front(4, 4);
            reconfig_data_format_srca(1, 4);
            copy_init(4);
            for (uint32_t j = 0; j < 4; j++)
                copy_tile(4, j, j);
            cb_pop_front(4, 4);
            reconfig_data_format_srca(4, 1);
            matmul_init(0, 1);
        }
        for (uint32_t block = 0; block < size; block++) {
            cb_wait_front(0, 3);
            cb_wait_front(1, 12);
            for (uint32_t k = 0; k < 3; k++)
                for (uint32_t j = 0; j < 4; j++)
                    matmul_tiles(0, 1, k, k * 4 + j, j);
            cb_pop_front(0, 3);
            cb_pop_front(1, 12);
        }
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++)
            pack_tile(j, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    }
}
