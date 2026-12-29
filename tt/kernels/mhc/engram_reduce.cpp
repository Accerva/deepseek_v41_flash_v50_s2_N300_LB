// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "common.h"

// Engram Merge Chip Reducer Writer (Core 48, BRISC):
// Ships chip_partial (CB 16) -> own pool + fabric senders.
// Pops global_sum (CB 16), repacks 12 cols [x_sq[0..3], dot[0..3], k_sq[0..3]] -> CB 1.
// Pops gate_hi/lo (CB 17), packs gate_hilo[N_ROWS][4] (512 B) -> multicasts to 20 workers
void kernel_main() {
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(0);
    static_assert(N_ROWS == 32);

    const uint32_t chip = get_arg_val<uint32_t>(0);
    const uint32_t pool_base = get_arg_val<uint32_t>(1);
    const uint32_t bcast_l1 = get_arg_val<uint32_t>(2);
    const uint32_t sem_ar_recv = get_arg_val<uint32_t>(3);
    const uint32_t sem_ar_send = get_arg_val<uint32_t>(4);
    const uint32_t sem_sync = get_arg_val<uint32_t>(5);
    const uint32_t self_xy = get_arg_val<uint32_t>(6);
    const uint32_t r0_start = get_arg_val<uint32_t>(7);
    const uint32_t r0_end = get_arg_val<uint32_t>(8);
    const uint32_t r1_start = get_arg_val<uint32_t>(9);
    const uint32_t r1_end = get_arg_val<uint32_t>(10);
    const uint32_t n_senders = get_arg_val<uint32_t>(11);
    // Args 12 .. 12 + n_senders - 1:   sender physical xy
    // Args 12 + n_senders .. +19:      20 worker physical xy

    // Ship chip_partial (CB 16) to own pool + fabric senders
    cb_wait_front(16, 1);
    const uint32_t part_l1 = get_read_ptr(16);
    noc_async_write(part_l1, get_noc_addr(self_xy & 255u, self_xy >> 8, pool_base + chip * 4096u), 4096);
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(12u + s);
        noc_async_write(part_l1, get_noc_addr(xy & 255u, xy >> 8, pool_base), 4096);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(self_xy & 255u, self_xy >> 8, sem_ar_recv), 1);
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(12u + s);
        noc_semaphore_inc(get_noc_addr(xy & 255u, xy >> 8, sem_ar_send), 1);
    }
    cb_pop_front(16, 1);

    // Pop global_sum (CB 16) and repack cols 0..11 into SFPU tile layout (CB 1)
    cb_wait_front(16, 1);
    asm volatile("" ::: "memory");
    const auto *__restrict__ gsum = reinterpret_cast<const uint32_t *>(get_read_ptr(16));
    cb_reserve_back(1, 1);
    auto *__restrict__ sin = reinterpret_cast<uint32_t *>(get_write_ptr(1));
    for (uint32_t k = 0; k < 12u; ++k) {
        uint32_t s_base = ((k >> 3) << 8) | (((k & 7u) >> 1) << 6) | (k & 1u);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint32_t g_idx = ((r >> 4) << 9) | ((r & 15u) << 4) | k; // k < 12 < 16 -> col_face == 0
            uint32_t s_idx = s_base | ((r >> 3) << 4) | ((r & 7u) << 1);
            sin[s_idx] = gsum[g_idx];
        }
    }
    asm volatile("" ::: "memory");
    cb_push_back(1, 1);
    cb_pop_front(16, 1);

    // Pop gate_hi/lo (CB 17, 2 BF16 tiles) -> pack gate_hilo[N_ROWS][4] -> multicast to 20 workers
    cb_wait_front(17, 2);
    asm volatile("" ::: "memory");
    const auto *__restrict__ ghi = reinterpret_cast<const uint16_t *>(get_read_ptr(17));
    const auto *__restrict__ glo = reinterpret_cast<const uint16_t *>(get_read_ptr(17) + 2048u);
    cb_reserve_back(4, 1);
    const uint32_t mcast_src = get_write_ptr(4);
    auto *__restrict__ m_gate = reinterpret_cast<uint32_t *>(mcast_src);
    for (uint32_t r = 0; r < N_ROWS; ++r) {
        uint32_t tok_off = ((r >> 3) << 4) | ((r & 7u) << 1);
        for (uint32_t h = 0; h < 4u; ++h) {
            uint32_t si = ((h >> 1) << 6) | (h & 1u) | tok_off;
            m_gate[r * 4u + h] = (static_cast<uint32_t>(ghi[si]) << 16) | static_cast<uint32_t>(glo[si]);
        }
    }
    asm volatile("" ::: "memory");
    cb_pop_front(17, 2);

    const uint32_t mcast_bytes = N_ROWS * 16u; // 512 B
    auto mcast_addr = [&](uint32_t s_xy, uint32_t e_xy, uint32_t addr) -> uint64_t {
        uint32_t x0 = s_xy & 255u, y0 = s_xy >> 8;
        uint32_t x1 = e_xy & 255u, y1 = e_xy >> 8;
        return (noc_index == 0) ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };
    noc_async_write_multicast(mcast_src, mcast_addr(r0_start, r0_end, bcast_l1), mcast_bytes, 16);
    noc_async_write_multicast(mcast_src, mcast_addr(r1_start, r1_end, bcast_l1), mcast_bytes, 4);
    noc_async_write_barrier();

    for (uint32_t w = 0; w < 20u; ++w) {
        uint32_t wxy = get_arg_val<uint32_t>(12u + n_senders + w);
        noc_semaphore_inc(get_noc_addr(wxy & 255u, wxy >> 8, sem_sync), 1);
    }
    noc_async_atomic_barrier();
    cb_push_back(4, 1);
    cb_pop_front(4, 1);
}
