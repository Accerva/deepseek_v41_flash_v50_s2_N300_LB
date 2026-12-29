// SPDX-License-Identifier: Apache-2.0
// P1.2b 28-Core 4-Way K-Split QKV Writer (reads x slice K_SUB=40; helpers push FP32 partial -> owner ships BF16!).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t K_SUB = get_compile_time_arg_val(0);    // 40
    constexpr uint32_t IS_OWNER = get_compile_time_arg_val(1); // 1 on cores 0..6, 0 on helpers
    constexpr uint32_t ROWS = get_compile_time_arg_val(2);     // 16 or 32
    constexpr auto a_x = TensorAccessorArgs<3>();
    constexpr uint32_t live = ROWS * 64u;

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_start = get_arg_val<uint32_t>(1);  // 0, 40, 80, 120
    const uint32_t split_id = get_arg_val<uint32_t>(2); // 0 (owner) or 1, 2, 3 (helper)
    const uint32_t part_l1 = get_arg_val<uint32_t>(3);  // owner L1 addr of 3-tile qkv_part_buf
    const uint32_t sem_ksplit = get_arg_val<uint32_t>(4);
    const uint32_t owner_xy = get_arg_val<uint32_t>(5);
    // If IS_OWNER:
    //   6: col (0..6)
    //   7: pool_base (self.scratch)
    //   8: sem_send (self.addr[1])
    //   9: n_dests (len(peers))
    //   10 .. 10 + n_dests - 1: peer xys (fabric senders + local receiver)

    const auto x = TensorAccessor(a_x, x_addr, 2048);

    // 1. Stream K_SUB=40 tiles of x into CB 0 in batches of 8
    for (uint32_t i = 0; i < K_SUB; i += 8u) {
        cb_reserve_back(0, 8);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 8u; ++j) {
            noc_async_read(get_noc_addr(k_start + i + j, x), dst + j * 2048u, live);
        }
        noc_async_read_barrier();
        cb_push_back(0, 8);
    }

    if constexpr (!IS_OWNER) {
        // 2a. Helper: ship 4096 B FP32 partial tile -> owner L1 slot (split_id - 1) & signal sem_ksplit
        cb_wait_front(16, 1);
        const uint32_t ox = owner_xy & 255u, oy = owner_xy >> 8;
        noc_async_write(get_read_ptr(16), get_noc_addr(ox, oy, part_l1 + (split_id - 1u) * 4096u), 4096);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(ox, oy, sem_ksplit), 1);
        cb_pop_front(16, 1);
        noc_async_atomic_barrier();
    } else {
        // 2b. Owner: wait for 3 helper partials -> expose CB 2 (sharded over qkv_part_buf) to compute!
        cb_reserve_back(2, 3);
        auto *sk = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_ksplit);
        noc_semaphore_wait(sk, 3);
        noc_semaphore_set(sk, 0);
        cb_push_back(2, 3);

        // 3. Wait for final BF16 tile (CB 16) -> ship to fabric senders + local receiver (identical to flow_emit!)
        cb_wait_front(16, 1);
        const uint32_t src = get_read_ptr(16);
        const uint32_t col = get_arg_val<uint32_t>(6);
        const uint32_t pool_base = get_arg_val<uint32_t>(7);
        const uint32_t sem_send = get_arg_val<uint32_t>(8);
        const uint32_t n_dests = get_arg_val<uint32_t>(9);
        const uint32_t dst_off = pool_base + live * col;
        for (uint32_t j = 0; j < n_dests; ++j) {
            uint32_t xy = get_arg_val<uint32_t>(10u + j);
            noc_async_write(src, get_noc_addr(xy & 255u, xy >> 8, dst_off), live);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < n_dests; ++j) {
            uint32_t xy = get_arg_val<uint32_t>(10u + j);
            noc_semaphore_inc(get_noc_addr(xy & 255u, xy >> 8, sem_send), 1);
        }
        cb_pop_front(16, 1);
        noc_async_atomic_barrier();
    }
}
