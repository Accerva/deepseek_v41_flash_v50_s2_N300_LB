// SPDX-License-Identifier: Apache-2.0
// - Odd core  (IS_EVEN=0): computes U = x @ W3 (3 BF16 tiles) -> CB 16 (Writer sends 6 KB to Even core's L1!).
// - Even core (IS_EVEN=1): computes G = x @ W1 (3 BF16 tiles) -> CB 18, waits for Odd core's U (CB 5) + Score (CB 4),
//   executes exact `clamp(G, -inf, 10) -> silu(G) * clamp(U, -10, 10) * score` in hardware SFPU -> BFP8_B CB 16
//   (`actbuf`)!
// Eliminates 100% of standalone `act` op dispatches and 100% of `m.gates[1]` writes/reads!
#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);       // 3
    constexpr uint32_t IS_EVEN = get_compile_time_arg_val(1); // 1 = W1+SiLU, 0 = W3 only

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, IS_EVEN ? 18 : 16);
    matmul_block_init(0, 1, 0, N, 1, 4);

    uint32_t count = 0;
    UNPACK(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    MATH(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)
    PACK(count = mailbox_read(ckernel::ThreadId::BriscThreadId);)

    for (uint32_t e = 0; e < count; ++e) {
        if constexpr (IS_EVEN == 1u) {
            if (e > 0u) {
                reconfig_data_format(1, 0);
                matmul_block_init(0, 1, 0, N, 1, 4);
            }
        }
        tile_regs_acquire();
        for (uint32_t k = 0; k < 160u; k += 4u) {
            cb_wait_front(0, 4);
            cb_wait_front(1, 4u * N);
            for (uint32_t r = 0; r < 4u; ++r) {
                matmul_block(0, 1, r, r * N, 0, 0, N, 1, 4);
            }
            cb_pop_front(0, 4);
            cb_pop_front(1, 4u * N);
        }
        tile_regs_commit();

        if constexpr (IS_EVEN == 0u) {
            // Odd core: pack 3 BF16 Up tiles -> CB 16
            cb_reserve_back(16, N);
            tile_regs_wait();
            for (uint32_t j = 0; j < N; ++j)
                pack_tile(j, 16);
            tile_regs_release();
            cb_push_back(16, N);
        } else {
            // Even core: pack 3 BF16 Gate tiles -> local CB 18, then run exact SiLU(clamp(G)) * clamp(U) * score!
            pack_reconfig_data_format(18);
            cb_reserve_back(18, N);
            tile_regs_wait();
            for (uint32_t j = 0; j < N; ++j)
                pack_tile(j, 18);
            tile_regs_release();
            cb_push_back(18, N);

            cb_wait_front(18, N);
            cb_wait_front(5, N); // Odd core's U tiles (arrived via 1-hop NoC into L1!)
            cb_wait_front(4, 1); // Routing score tile (prefetched by Reader!)
            reconfig_data_format_srca(18);
            copy_init(18);
            pack_reconfig_data_format(16);

            cb_reserve_back(16, N);
            for (uint32_t j = 0; j < N; ++j) {
                tile_regs_acquire();
                copy_tile(18, j, 0); // G
                copy_tile(5, j, 1);  // U
                copy_tile(4, 0, 2);  // score
                clamp_tile_init();
                clamp_tile(0, 0xff800000, 0x41200000); // [-inf, +10.0]
                clamp_tile(1, 0xc1200000, 0x41200000); // [-10.0, +10.0]
                silu_tile_init();
                silu_tile(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, 16);
                tile_regs_release();
            }
            cb_push_back(16, N);
            cb_pop_front(18, N);
            cb_pop_front(5, N);
            cb_pop_front(4, 1);
        }
    }
}
