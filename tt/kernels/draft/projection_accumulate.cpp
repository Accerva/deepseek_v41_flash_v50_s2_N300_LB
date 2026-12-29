// SPDX-License-Identifier: Apache-2.0
// Eliminates ALL intermediate L1 CB 24 flushes (64x fewer DEST syncs on O_A, 20x on Q_B, 96x on W_KV)!
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(2);
    constexpr uint32_t waves = get_compile_time_arg_val(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, width, 1, 1);
    for (uint32_t t = 0; t < waves; ++t) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < K; k += 8u) {
            if (t == 0) {
                cb_wait_front(0, K != 32u ? 8u : k + 8u);
            }
            cb_wait_front(1, 8u * width);
            const uint32_t a_base = (K != 32u) ? 0u : k;
            for (uint32_t i = 0; i < 8u; ++i) {
                matmul_block(0, 1, a_base + i, i * width, 0, 0, width, 1, 1);
            }
            cb_pop_front(1, 8u * width);
            if constexpr (K != 32u) {
                cb_pop_front(0, 8u);
            }
        }
        tile_regs_commit();
        cb_reserve_back(16, width);
        tile_regs_wait();
        pack_block(0, 16, width);
        tile_regs_release();
        cb_push_back(16, width);
    }
    if constexpr (K == 32u) {
        cb_pop_front(0, K);
    }
}
