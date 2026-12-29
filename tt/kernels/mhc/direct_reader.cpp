// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// CB0 and CB2 alias the local and TP8 receive buffers respectively.
void kernel_main() {
    static_assert(get_compile_time_arg_val(0) == 0);
    constexpr bool controls = get_compile_time_arg_val(2);
    // During the local reduction, place the 27 controls directly in the
    // final CB1 slot. This FIFO has no previous occupant in this program.
    cb_reserve_back(1, controls ? 3 : 1);
    const unsigned inputs = get_write_ptr(1);
    if constexpr (controls) {
        auto *mt = reinterpret_cast<uint32_t *>(inputs + 8192u);
        for (unsigned q = 0; q < 27; ++q) {
            unsigned v = get_arg_val<uint32_t>(3 + q);
            unsigned base = ((q >> 3) << 8) | (((q & 7) >> 1) << 6) | (q & 1);
#pragma GCC unroll 8
            for (unsigned row = 0; row < 32; ++row)
                mt[base + 2 * row] = v;
        }
    }
    uint32_t sem_local_20 = get_arg_val<uint32_t>(1);
    auto *s20 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_local_20);
    noc_semaphore_wait(s20, 20);
    noc_semaphore_set(s20, 0);
    cb_reserve_back(0, 20);
    cb_push_back(0, 20);

    auto *received = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_arg_val<uint32_t>(2));
    noc_semaphore_wait(received, 8);
    noc_semaphore_set(received, 0);
    asm volatile("" ::: "memory");
    cb_reserve_back(2, 8);
    cb_push_back(2, 8);

    // Release the first tile immediately. Transpose the unchanged 26
    // columns for Sinkhorn while the writer posts the inverse-RMS column.
    cb_wait_front(18, 1);
    asm volatile("" ::: "memory");
    const auto *gsum = reinterpret_cast<const uint32_t *>(get_read_ptr(18));
    auto *inv = reinterpret_cast<uint32_t *>(inputs);
    for (unsigned r = 0; r < 32; ++r)
        inv[768 + 2 * r] = gsum[((r >> 4) << 9) + 256 + ((r & 15) << 4) + 8];
    asm volatile("" ::: "memory");
    cb_push_back(1, 1);
    if constexpr (controls) {
        auto *coeff = reinterpret_cast<uint32_t *>(inputs + 4096u);
        for (unsigned q = 0; q < 26; ++q) {
            const unsigned base = ((q >> 3) << 8) | (((q & 7) >> 1) << 6) | (q & 1);
            const auto *src = gsum + ((q >> 4) << 8) + (q & 15);
#pragma GCC unroll 8
            for (unsigned r = 0; r < 16; ++r) {
                coeff[base + 2 * r] = src[16 * r];
                coeff[base + 2 * r + 32] = src[16 * r + 512];
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(1, 2);
    }
    cb_pop_front(18, 1);
}
