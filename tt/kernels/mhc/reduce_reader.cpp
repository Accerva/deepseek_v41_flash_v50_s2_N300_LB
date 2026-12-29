// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Chip Reducer Reader (Core 48):
// Waits for 20 local workers (sem_local_20 == 20) -> pushes 20 tiles from b.pool + 32768 to CB 0.
// Waits for 8 TP8 chips (sem_ar_recv == 8) -> pushes 8 tiles from b.pool + 0 in logical order 0..7 to CB 0.
void kernel_main() {
    const uint32_t pool_base = get_arg_val<uint32_t>(0);
    const uint32_t sem_local_20 = get_arg_val<uint32_t>(1);
    const uint32_t sem_ar_recv = get_arg_val<uint32_t>(2);

    // Wait for all 20 local workers to deposit their partial_tile into pool_base + 32768 + col*4096
    auto *s20 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_local_20);
    noc_semaphore_wait(s20, 20);
    noc_semaphore_set(s20, 0);

    // Stream 20 tiles into CB 0 (depth 8) in batches of 4
    for (uint32_t b = 0; b < 20; b += 4) {
        cb_reserve_back(0, 4);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read(get_noc_addr(pool_base + 32768u + (b + j) * 4096u), dst + j * 4096u, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(0, 4);
    }

    // Wait for all 8 TP8 chips (1 local + 7 remote via fabric) to deposit chip_partial into pool_base + chip*4096
    auto *s8 = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(sem_ar_recv);
    noc_semaphore_wait(s8, 8);
    noc_semaphore_set(s8, 0);

    // Stream 8 chip tiles in 2 batches of 4 (CB 0 depth = 4 -> always aligned, zero ring wrap)
    for (uint32_t b = 0; b < 8; b += 4) {
        cb_reserve_back(0, 4);
        uint32_t dst4 = get_write_ptr(0);
        for (uint32_t j = 0; j < 4; ++j) {
            noc_async_read(get_noc_addr(pool_base + (b + j) * 4096u), dst4 + j * 4096u, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(0, 4);
    }
}
