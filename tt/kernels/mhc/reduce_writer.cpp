// SPDX-License-Identifier: Apache-2.0
// Release the inverse RMS before computing the Sinkhorn coefficients.
// Each worker consumes two separate multicasts into adjacent L1 regions.
#include "api/dataflow/dataflow_api.h"
#include "common.h"

void kernel_main() {
    constexpr uint32_t DO_CONTROLS = get_compile_time_arg_val(0);
    constexpr uint32_t N_ROWS = get_compile_time_arg_val(1);
    static_assert(N_ROWS == 32);
    constexpr uint32_t WRITE_MIX_DRAM = get_compile_time_arg_val(2);
    constexpr auto a_mix = TensorAccessorArgs<3>();

    const uint32_t ar_slot = get_arg_val<uint32_t>(0); // 8 * parity + chip
    const uint32_t pool_base = get_arg_val<uint32_t>(1);
    const uint32_t bcast_l1 = get_arg_val<uint32_t>(2);
    const uint32_t mix_addr = get_arg_val<uint32_t>(3);
    const uint32_t sem_ar_recv = get_arg_val<uint32_t>(4);
    const uint32_t sem_ar_send = get_arg_val<uint32_t>(5);
    const uint32_t sem_sync = get_arg_val<uint32_t>(6);
    const uint32_t sem_mix_ready = get_arg_val<uint32_t>(7);
    const uint32_t self_xy = get_arg_val<uint32_t>(8);
    const uint32_t r0_start = get_arg_val<uint32_t>(9);
    const uint32_t r0_end = get_arg_val<uint32_t>(10);
    const uint32_t r1_start = get_arg_val<uint32_t>(11);
    const uint32_t r1_end = get_arg_val<uint32_t>(12);
    const uint32_t n_senders = get_arg_val<uint32_t>(13);

    const auto mix_acc = TensorAccessor(a_mix, mix_addr, 4096);

    auto mcast_addr = [&](uint32_t s_xy, uint32_t e_xy, uint32_t addr) -> uint64_t {
        uint32_t x0 = s_xy & 255u, y0 = s_xy >> 8;
        uint32_t x1 = e_xy & 255u, y1 = e_xy >> 8;
        return (noc_index == 0) ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                : get_noc_multicast_addr(x1, y1, x0, y0, addr);
    };

    // Ship chip_partial (CB 16) to own pool + fabric senders
    cb_wait_front(16, 1);
    const uint32_t part_l1 = get_read_ptr(16);
    noc_async_write(part_l1, get_noc_addr(self_xy & 255u, self_xy >> 8, pool_base + ar_slot * 4096u), 4096);
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(14u + s);
        noc_async_write(part_l1, get_noc_addr(xy & 255u, xy >> 8, pool_base), 4096);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(self_xy & 255u, self_xy >> 8, sem_ar_recv), 1);
    for (uint32_t s = 0; s < n_senders; ++s) {
        uint32_t xy = get_arg_val<uint32_t>(14u + s);
        noc_semaphore_inc(get_noc_addr(xy & 255u, xy >> 8, sem_ar_send), 1);
    }
    cb_pop_front(16, 1);

    // Reader prepares normalization and Sinkhorn input on CB1 while
    // the writer multicasts the inverse RMS from CB17.
    cb_reserve_back(4, 2);
    const uint32_t mcast_src = get_write_ptr(4);
    const uint32_t dram_src = mcast_src + 4096u;
    // Release the packed inverse RMS to all 20 workers.
    {
        cb_wait_front(17, 2);
        asm volatile("" ::: "memory");
        const auto *__restrict__ sout_hi = reinterpret_cast<const uint16_t *>(get_read_ptr(17));
        const auto *__restrict__ sout_lo = reinterpret_cast<const uint16_t *>(get_read_ptr(17) + 2048u);
        auto *__restrict__ m_inv = reinterpret_cast<uint32_t *>(mcast_src);
        for (uint32_t r = 0; r < N_ROWS; ++r) {
            uint32_t si = 768u | ((r >> 3) << 4) | ((r & 7u) << 1);
            m_inv[r] = (static_cast<uint32_t>(sout_hi[si]) << 16) | static_cast<uint32_t>(sout_lo[si]);
        }
        asm volatile("" ::: "memory");
        cb_pop_front(17, 2);

        noc_async_write_multicast(mcast_src, mcast_addr(r0_start, r0_end, bcast_l1), 128u, 16);
        noc_async_write_multicast(mcast_src, mcast_addr(r1_start, r1_end, bcast_l1), 128u, 4);
        noc_async_write_barrier();
        for (uint32_t w = 0; w < 20u; ++w) {
            uint32_t wxy = get_arg_val<uint32_t>(14u + n_senders + w);
            noc_semaphore_inc(get_noc_addr(wxy & 255u, wxy >> 8, sem_sync), 1);
        }
    }

    // Multicast the 32 x 24 packed coefficients after the inverse RMS block.
    if constexpr (DO_CONTROLS) {
        cb_wait_front(17, 2);
        asm volatile("" ::: "memory");
        const auto *__restrict__ sout_hi = reinterpret_cast<const uint16_t *>(get_read_ptr(17));
        const auto *__restrict__ sout_lo = reinterpret_cast<const uint16_t *>(get_read_ptr(17) + 2048u);
        if constexpr (get_compile_time_arg_val(5)) {
            // The inverse RMS occupies [0,128). CB17 stays live until all
            // four writes to the two worker rectangles have completed.
            constexpr uint32_t bytes = 24 * N_ROWS * sizeof(uint16_t);
            static_assert(bytes == 1536 && 128 + 2 * bytes <= 4096);
            const uint32_t src = get_read_ptr(17);
            for (uint32_t part = 0; part < 2; ++part) {
                const uint32_t dst = bcast_l1 + 128u + part * bytes;
                noc_async_write_multicast(src + 2048u * part, mcast_addr(r0_start, r0_end, dst), bytes, 16);
                noc_async_write_multicast(src + 2048u * part, mcast_addr(r1_start, r1_end, dst), bytes, 4);
            }
            // Engram and the next mHC boundary use the original 32-word
            // row stride in DRAM, independently of the L1 broadcast layout.
            if constexpr (WRITE_MIX_DRAM) {
                auto *out = reinterpret_cast<uint32_t *>(dram_src);
                const auto *hi = reinterpret_cast<const uint32_t *>(sout_hi);
                const auto *lo = reinterpret_cast<const uint32_t *>(sout_lo);
                for (uint32_t r = 0; r < N_ROWS; ++r) {
#pragma GCC unroll 12
                    for (uint32_t q = 0; q < 12; ++q) {
                        const uint32_t h = hi[32 * q + r], l = lo[32 * q + r];
                        out[r * 32 + 2 * q] = (h << 16) | (l & 65535u);
                        out[r * 32 + 2 * q + 1] = (h & 0xffff0000u) | (l >> 16);
                    }
                }
            }
            asm volatile("" ::: "memory");
            noc_async_write_barrier();
            cb_pop_front(17, 2);
        } else {
            auto *__restrict__ m_mix = reinterpret_cast<uint32_t *>(mcast_src + 128u);
            auto *__restrict__ d_mix = reinterpret_cast<uint32_t *>(dram_src);
            // A pair of adjacent control coefficients is a naturally aligned
            // word in each half-plane. Reconstruct the two original FP32 values
            // with shifts only. No BF16 conversion or additional rounding.
            const auto *__restrict__ hi = reinterpret_cast<const uint32_t *>(sout_hi);
            const auto *__restrict__ lo = reinterpret_cast<const uint32_t *>(sout_lo);
            for (uint32_t r = 0; r < N_ROWS; r++) {
                auto *mr = m_mix + r * 24u;
                auto *dr = d_mix + r * 32u;
    #pragma GCC unroll 12
                for (uint32_t q = 0; q < 12; q++) {
                    const unsigned at = ((q >> 2) << 7) | ((q & 3) << 5) | r;
                    const uint32_t h = hi[at], l = lo[at];
                    const uint32_t a = (h << 16) | (l & 65535u);
                    const uint32_t b = (h & 0xffff0000u) | (l >> 16);
                    mr[q * 2] = a;
                    mr[q * 2 + 1] = b;
                    if constexpr (WRITE_MIX_DRAM) {
                        dr[q * 2] = a;
                        dr[q * 2 + 1] = b;
                    }
                }
            }
            asm volatile("" ::: "memory");
            cb_pop_front(17, 2);

            const uint32_t mix_bytes = N_ROWS * 96u;
            noc_async_write_multicast(mcast_src + 128u, mcast_addr(r0_start, r0_end, bcast_l1 + 128u), mix_bytes, 16);
            noc_async_write_multicast(mcast_src + 128u, mcast_addr(r1_start, r1_end, bcast_l1 + 128u), mix_bytes, 4);
            noc_async_write_barrier();
        }
        for (uint32_t w = 0; w < 20u; ++w) {
            uint32_t wxy = get_arg_val<uint32_t>(14u + n_senders + w);
            noc_semaphore_inc(get_noc_addr(wxy & 255u, wxy >> 8, sem_mix_ready), 1);
        }
        if constexpr (WRITE_MIX_DRAM) {
            noc_async_write(dram_src, get_noc_addr(0, mix_acc), 4096);
            noc_async_write_barrier();
        }
    }

    noc_async_atomic_barrier();
    cb_push_back(4, 2);
    cb_pop_front(4, 2);
}
