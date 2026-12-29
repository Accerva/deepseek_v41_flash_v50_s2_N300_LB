// SPDX-License-Identifier: Apache-2.0
// Q lanes 48..55 are the eight fabric endpoints. Publish each endpoint
// independently to exactly the RMS shards consuming its seven tiles.

#include "api/dataflow/dataflow_api.h"
#include "../mhc/common.h"

static inline void rms_output6() {
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(0);
    constexpr uint32_t M_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t G_CORES = get_compile_time_arg_val(2);
    constexpr uint32_t IS_REDUCER = get_compile_time_arg_val(3);
    constexpr auto a_out = TensorAccessorArgs<4>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_t0 = get_arg_val<uint32_t>(1);  // 0..35 for Q, 0..12 for KV
    const uint32_t local_j = get_arg_val<uint32_t>(2); // 0..G_CORES-1
    const uint32_t pool_base = get_arg_val<uint32_t>(3);
    const uint32_t red_xy = get_arg_val<uint32_t>(4);
    const uint32_t sem_part = get_arg_val<uint32_t>(5);
    const uint32_t sem_done = get_arg_val<uint32_t>(6);
    // If IS_REDUCER: args 7, 8 = mcast_start_xy, mcast_end_xy; args 9..9+G_CORES-1 = group worker xys

    const auto out_acc = TensorAccessor(a_out, out_addr, 2048);

    // 1. Ship partial tile (CB 19) -> group reducer pool_base + local_j * 4096 & signal sem_part
    cb_wait_front(19, 1);
    const uint32_t rx = red_xy & 255u, ry = red_xy >> 8;
    noc_async_write(get_read_ptr(19), get_noc_addr(rx, ry, pool_base + local_j * 4096u), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(rx, ry, sem_part), 1);
    cb_pop_front(19, 1);

    // 2. If IS_REDUCER: pop folded sum (CB 19) -> repack col 0 -> CB 3 -> pop inv_rms hi/lo (CB 17) -> multicast!
    const uint32_t bcast_off = 32768u; // pool_base + 32768 (disjoint from 8 * 4096 = 32768 partials!)
    if constexpr (IS_REDUCER) {
        cb_wait_front(19, 1);
        asm volatile("" ::: "memory");
        const auto *__restrict__ gsum = reinterpret_cast<const uint32_t *>(get_read_ptr(19));
        cb_reserve_back(3, 1);
        auto *__restrict__ sin = reinterpret_cast<uint32_t *>(get_write_ptr(3));
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint32_t g_idx = ((r >> 4) << 9) | ((r & 15u) << 4); // col == 0
            uint32_t s_idx = ((r >> 3) << 4) | ((r & 7u) << 1);  // idx == 0
            sin[s_idx] = gsum[g_idx];
        }
        asm volatile("" ::: "memory");
        cb_push_back(3, 1);
        cb_pop_front(19, 1);

        cb_wait_front(17, 2);
        asm volatile("" ::: "memory");
        const auto *__restrict__ ihi = reinterpret_cast<const uint16_t *>(get_read_ptr(17));
        const auto *__restrict__ ilo = reinterpret_cast<const uint16_t *>(get_read_ptr(17) + 2048u);
        auto *__restrict__ mbuf = reinterpret_cast<uint32_t *>(pool_base + bcast_off + 256u);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint32_t si = ((r >> 3) << 4) | ((r & 7u) << 1);
            mbuf[r] = (static_cast<uint32_t>(ihi[si]) << 16) | static_cast<uint32_t>(ilo[si]);
        }
        asm volatile("" ::: "memory");
        cb_pop_front(17, 2);

        // Ship 128 B inv_rms hi/lo directly to each group core (4 or 8 cores -> <100 ns, zero mcast/harvesting risk!)
        for (uint32_t j = 0; j < G_CORES; ++j) {
            uint32_t wxy = get_arg_val<uint32_t>(9u + j);
            noc_async_write(pool_base + bcast_off + 256u, get_noc_addr(wxy & 255u, wxy >> 8, pool_base + bcast_off),
                            N_ROWS * 4u);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < G_CORES; ++j) {
            uint32_t wxy = get_arg_val<uint32_t>(9u + j);
            noc_semaphore_inc(get_noc_addr(wxy & 255u, wxy >> 8, sem_done), 1);
        }
    }

    // 3. Wait for inv_rms multicast -> push col-bcast BF16 pair into CB 4
    auto *sd = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_done);
    noc_semaphore_wait(sd, 1);
    noc_semaphore_set(sd, 0);
    asm volatile("" ::: "memory");
    cb_reserve_back(4, 2);
    {
        uint32_t p = get_write_ptr(4);
        fill_coef_pair_packed(p, p + 2048u, reinterpret_cast<const uint32_t *>(pool_base + bcast_off), 1u, 0u, N_ROWS);
    }
    cb_push_back(4, 2);

    // 4. Write M_TILES BF16 outputs (CB 16) -> DRAM qr / kr
    cb_wait_front(16, M_TILES);
    const uint32_t y_l1 = get_read_ptr(16);
    for (uint32_t t = 0; t < M_TILES; ++t) {
        noc_async_write(y_l1 + t * 2048u, get_noc_addr(out_t0 + t, out_acc), 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(16, M_TILES);
    noc_async_atomic_barrier();
}

void kernel_main() {
    constexpr unsigned G = get_compile_time_arg_val(2);
    if constexpr (G == 8) {
        constexpr unsigned at = get_compile_time_arg_val(3) ? 17 : 7;
        auto ready = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(at);
        // The catalogue encodes seven local producers or the original number
        // of remote fragments. Only the last remote packet now signals.
        const auto producers = get_arg_val<uint32_t>(at + 1);
        noc_semaphore_wait(ready, producers == 7u ? 7u : 1u);
        noc_semaphore_set(ready, 0);
        const auto signal = get_arg_val<uint32_t>(at + 2);
        for (unsigned j = 0; j < get_arg_val<uint32_t>(at + 3); j++) {
            auto xy = get_arg_val<uint32_t>(at + 4 + j);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, signal), 1);
        }
    }
    rms_output6();
}
