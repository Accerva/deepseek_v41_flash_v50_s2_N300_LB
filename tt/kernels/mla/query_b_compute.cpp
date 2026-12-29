// SPDX-License-Identifier: Apache-2.0
// Fixed 40x4 Q_B projection. Keep the two-tile FP32 contribution and its
// addition order. The packer alone owns CB24 until it publishes pair 19.
// Explicit tile offsets reuse four slots without eighteen extra rounds
// of PACK-to-UNPACK CB traffic. Pair 20 uses the original DST reload.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr unsigned K = get_compile_time_arg_val(0);
    static_assert(K == 40 && get_compile_time_arg_val(2) == 4 && get_compile_time_arg_val(3) == 1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, 4, 1, 2);
    cb_reserve_back(24, 4);
    pack_reconfig_data_format(24);
    pack_reconfig_l1_acc(0);
    for (unsigned k = 0; k < K - 2; k += 2) {
        if (!(k % 8)) {
            cb_wait_front(0, 8);
            cb_wait_front(1, 32);
        }
        tile_regs_acquire();
        matmul_block(0, 1, k % 8, 4 * (k % 8), 0, 0, 4, 1, 2);
        matmul_block(0, 1, k % 8 + 1, 4 * (k % 8 + 1), 0, 0, 4, 1, 2);
        tile_regs_commit();
        tile_regs_wait();
        if (k == 2)
            pack_reconfig_l1_acc(1);
        for (unsigned i = 0; i < 4; i++)
            pack_tile<true>(i, 24, i);
        tile_regs_release();
        if (k % 8 == 6) {
            cb_pop_front(1, 32);
            cb_pop_front(0, 8);
        }
    }
    cb_push_back(24, 4);
    tile_regs_acquire();
    reconfig_data_format_srca(1, 24);
    copy_init(24);
    cb_wait_front(24, 4);
    copy_block(24, 0, 0, 4);
    cb_pop_front(24, 4);
    reconfig_data_format_srca(24, 1);
    matmul_block_init(0, 1, 0, 4, 1, 2);
    matmul_block(0, 1, 6, 24, 0, 0, 4, 1, 2);
    matmul_block(0, 1, 7, 28, 0, 0, 4, 1, 2);
    tile_regs_commit();
    cb_reserve_back(16, 4);
    tile_regs_wait();
    pack_reconfig_data_format(16);
    pack_reconfig_l1_acc(0);
    pack_block(0, 16, 4);
    tile_regs_release();
    cb_push_back(16, 4);
    cb_pop_front(1, 32);
    cb_pop_front(0, 8);
}
