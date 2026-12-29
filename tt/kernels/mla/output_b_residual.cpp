// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const unsigned pool = get_arg_val<uint32_t>(0), addr = get_arg_val<uint32_t>(1), sem = get_arg_val<uint32_t>(2);
    for (unsigned j = 0; j < 2; j++) {
        unsigned xy = get_arg_val<uint32_t>(3 + j);
        noc_async_write(pool + 256 * 1024 + 4096 * j, get_noc_addr(xy & 255, xy >> 8, addr), 4096);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, sem), 1);
    }
    noc_async_atomic_barrier();
}
