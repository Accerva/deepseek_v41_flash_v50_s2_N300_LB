// SPDX-License-Identifier: Apache-2.0
// Engram projection accumulates 24 blocks of eight K tiles in FP32 L1.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t waves = get_compile_time_arg_val(3);
    constexpr uint32_t block = get_compile_time_arg_val(4);
    static_assert(K == 192 && width == 2 && waves == 1 && block == 8);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, width, 1, block);
    pack_reconfig_data_format(24);
    for (uint32_t k = 0; k < K; k += block) {
        cb_wait_front(0, block);
        cb_wait_front(1, block * width);
        tile_regs_acquire();
        bool last = k == K - block;
        if (last) {
            reconfig_data_format_srca(1, 24);
            copy_init(24);
            cb_wait_front(24, width);
            copy_block(24, 0, 0, width);
            cb_pop_front(24, width);
            reconfig_data_format_srca(24, 1);
            matmul_block_init(0, 1, 0, width, 1, block);
        }
        for (uint32_t i = 0; i < block; i++)
            matmul_block(0, 1, i, i * width, 0, 0, width, 1, block);
        tile_regs_commit();
        if (last) {
            cb_reserve_back(16, width);
            tile_regs_wait();
            pack_reconfig_data_format(16);
            pack_reconfig_l1_acc(0);
            pack_block(0, 16, width);
            tile_regs_release();
            cb_push_back(16, width);
        } else {
            cb_reserve_back(24, width);
            tile_regs_wait();
            if (k == 0 || k == block)
                pack_reconfig_l1_acc(k != 0);
            pack_block(0, 24, width);
            tile_regs_release();
            cb_push_back(24, width);
            if (k < K - 2 * block) {
                cb_wait_front(24, width);
                cb_pop_front(24, width);
            }
        }
        cb_pop_front(1, block * width);
        cb_pop_front(0, block);
    }
}
