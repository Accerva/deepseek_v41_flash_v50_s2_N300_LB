// SPDX-License-Identifier: Apache-2.0
// For each vocab tile column `t` owned by this core (7 or 8 tiles):
//   1. Pre-loads picked `logits[t]` (CB 2, FP32 UnpackToDestFp32) into FP32 DEST[0]!
//   2. Accumulates `aux[32, 256] @ W_bias[256, 32]` (8 K-tiles BF16 x BF16) DIRECTLY ON TOP OF DEST[0]!
//   3. Packs exact FP32 `values[t] = logits_picked[t] + bias[t]` -> L1 CB 16 for in-L1 BRISC Top-1/Top-2 reduction!
// ZERO DRAM write of `bias`, ZERO `tt.add`, ZERO DRAM write/read of `values`!
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t N_TILES = get_compile_time_arg_val(0); // 8 (cores 0..56) or 7 (cores 57..63)

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    pack_reconfig_data_format(16); // FP32 output to CB 16

    cb_wait_front(0, 8); // aux_tile stays resident in CB 0 for ALL N_TILES!

    for (uint32_t it = 0; it < N_TILES; ++it) {
        cb_wait_front(2, 1);
        cb_wait_front(1, 8);
        tile_regs_acquire();

        // 1. Pre-load picked FP32 logits tile into DEST[0]
        reconfig_data_format_srca(2);
        copy_init(2);
        copy_tile(2, 0, 0);

        // 2. Accumulate aux @ W_bias (8 BF16 K-tiles) DIRECTLY into FP32 DEST[0]!
        reconfig_data_format(1, 0);
        matmul_init(0, 1, 0);
        for (uint32_t k = 0; k < 8u; ++k) {
            matmul_tiles(0, 1, k, k, 0);
        }

        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);

        cb_pop_front(1, 8);
        cb_pop_front(2, 1);
    }
    cb_pop_front(0, 8);
}
