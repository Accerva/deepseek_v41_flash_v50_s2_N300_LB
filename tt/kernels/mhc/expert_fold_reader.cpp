// SPDX-License-Identifier: Apache-2.0
// Publish each 4 KiB expert shard in local L1 and signal all 20 mHC workers.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t output = get_arg_val<uint32_t>(0);
    const uint32_t fold_l1_addr = get_arg_val<uint32_t>(4);
    const uint32_t sem_y_ready = get_arg_val<uint32_t>(5);
    const uint32_t f_idx = get_arg_val<uint32_t>(6); // 0..9
    // Args 7..26: physical xy of the 20 mHC workers (0..19)

    for (uint32_t sub = 0; sub < 2u; ++sub) {
        const uint32_t worker = f_idx * 2u + sub; // 0..19
        const uint32_t i = worker % 5u;
        const uint32_t lane = worker / 5u;

        cb_reserve_back(0, 4);
        const uint32_t p = get_write_ptr(0);
        for (uint32_t r = 0; r < 4u; ++r) {
            for (uint32_t j = 0; j < 2; ++j) {
                const unsigned w = r * 10 + i * 2 + j;
                const auto input = get_noc_addr(18 + w % 8, 18 + w / 8, output + lane * 1024);
                noc_async_read(input, p + r * 2048 + j * 1024, 1024);
            }
        }
        noc_async_read_barrier();
        cb_push_back(0, 4);

        cb_wait_front(16, 1);
        noc_async_write(get_read_ptr(16), get_noc_addr(fold_l1_addr + sub * 2048u), 2048);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }

    for (uint32_t w = 0; w < 20u; ++w) {
        const uint32_t xy = get_arg_val<uint32_t>(7u + w);
        noc_semaphore_inc(get_noc_addr(xy & 255u, xy >> 8, sem_y_ready), 1);
    }
    noc_async_atomic_barrier();
}
