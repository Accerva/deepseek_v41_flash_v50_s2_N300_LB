// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Transfer one group of 32 KV vectors at a time to the next QK worker.
void kernel_main() {
    constexpr uint32_t chunks = get_compile_time_arg_val(0);
    uint32_t xy = get_arg_val<uint32_t>(0);
    uint32_t sem = get_arg_val<uint32_t>(1);
    uint32_t base = get_arg_val<uint32_t>(2);
    for (uint32_t t = 0; t < chunks; t++) {
        cb_wait_front(16, 16);
        const uint32_t p = get_read_ptr(16);
        for (uint32_t j = 0; j < 32768; j += 8192)
            noc_async_write(p + j, get_noc_addr(xy & 255, xy >> 8, base + t * 32768 + j), 8192);
        noc_async_write_barrier();
        cb_pop_front(16, 16);
        if (t % 4 == 3)
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, sem), 1);
    }
    noc_async_atomic_barrier();
}
