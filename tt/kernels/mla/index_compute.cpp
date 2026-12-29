// SPDX-License-Identifier: Apache-2.0
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/relu.h"

// 32 index heads, 32 positions per tile. The final matmul reduces
// across heads. Its replicated rows make the first row the score vector.
template <uint32_t dst> inline void publish() {
    tile_regs_commit();
    cb_reserve_back(dst, 1);
    tile_regs_wait();
    pack_tile(0, dst);
    tile_regs_release();
    cb_push_back(dst, 1);
}
void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    relu_tile_init();
    cb_wait_front(0, 5);
    for (uint32_t i = 0; i < blocks; ++i) {
        cb_wait_front(1, 4);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k)
            matmul_tiles(0, 1, k, k, 0);
        cb_pop_front(1, 4);
        relu_tile(0);
        publish<24>();
        cb_wait_front(24, 1);
        tile_regs_acquire();
        matmul_tiles(0, 24, 4, 0, 0);
        cb_pop_front(24, 1);
        publish<16>();
    }
    cb_pop_front(0, 5);
}
