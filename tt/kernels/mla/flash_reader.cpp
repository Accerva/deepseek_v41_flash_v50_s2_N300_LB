// SPDX-License-Identifier: Apache-2.0
// P1.4 Fused FlashAttention Reader (Cores 0..n-1, NCRISC):
// Reads Q (16 BF16 tiles -> CB 0) + ones_col0 (1 BFP8_B tile -> CB 6),
// and when PIPE == 1 (index layers), synchronizes KV blocks streaming from producer cores 32..32+n-1 into CB 1
// (b.pool)!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t N_KV = get_compile_time_arg_val(0); // 4 (local) or 20 (index/follower)
    constexpr uint32_t COUNT =
        get_compile_time_arg_val(1); // 0 (preloaded), 4 (local/follower piped), or 20 (index piped)
    constexpr auto a_q = TensorAccessorArgs<2>();
    constexpr auto a_ones = TensorAccessorArgs<a_q.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t ones_addr = get_arg_val<uint32_t>(1);
    const uint32_t q_idx = get_arg_val<uint32_t>(2);  // 0..n-1
    const uint32_t sem_kv = get_arg_val<uint32_t>(3); // unused if COUNT == 0

    const auto q_acc = TensorAccessor(a_q, q_addr, 2048);
    const auto ones_acc = TensorAccessor(a_ones, ones_addr, 1088);

    // 1. Read 16 Q tiles -> CB 0 and 1 ones_col0 tile -> CB 6
    cb_reserve_back(0, 16);
    const uint32_t q_l1 = get_write_ptr(0);
    for (uint32_t u = 0; u < 16u; ++u) {
        noc_async_read(get_noc_addr(q_idx * 16u + u, q_acc), q_l1 + u * 2048u, 2048);
    }
    cb_reserve_back(6, 1);
    noc_async_read(get_noc_addr(0, ones_acc), get_write_ptr(6), 1088);
    noc_async_read_barrier();
    cb_push_back(0, 16);
    cb_push_back(6, 1);

    // 2. Expose KV blocks in CB 1 (sharded b.pool) to compute

    if constexpr (COUNT > 0u) {
        auto *flag = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_kv);
        for (uint32_t g = 0; g < COUNT / 4u; ++g) {
            cb_reserve_back(1, 64);
            noc_semaphore_wait_min(flag, g + 1u);
            cb_push_back(1, 64);
        }
        noc_semaphore_set(flag, 0);
        if constexpr (N_KV > COUNT) {
            // Follower layers retain 16 compressed KV blocks (256 tiles) already resident in b.pool[128..640 KB]!
            cb_reserve_back(1, (N_KV - COUNT) * 16u);
            cb_push_back(1, (N_KV - COUNT) * 16u);
        }
    } else {
        cb_reserve_back(1, N_KV * 16u);
        cb_push_back(1, N_KV * 16u);
    }
}
