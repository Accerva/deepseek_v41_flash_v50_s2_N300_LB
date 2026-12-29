// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t waves = get_compile_time_arg_val(3);
    // Match the native two-tile K blocks and FP32 L1 accumulation.
    // The final block reloads the partial into DEST before multiplying.
    constexpr uint32_t block = 2;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, width, 1, block);
    for (uint32_t t = 0; t < waves; t++) {
        pack_reconfig_data_format(24);
        for (uint32_t k = 0; k < K; k += block) {
            if (k % 8 == 0) {
                if (t == 0)
                    cb_wait_front(0, K == 160 ? 8 : k + 8);
                cb_wait_front(1, 8 * width);
            }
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
                matmul_block(0, 1, (K == 160 ? k % 8 : k) + i, (k % 8 + i) * width, 0, 0, width, 1, block);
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
            if ((k + block) % 8 == 0)
                cb_pop_front(1, 8 * width);
            if constexpr (K == 160)
                if ((k + block) % 8 == 0)
                    cb_pop_front(0, 8);
        }
    }
    if constexpr (K != 160)
        cb_pop_front(0, K);
}
