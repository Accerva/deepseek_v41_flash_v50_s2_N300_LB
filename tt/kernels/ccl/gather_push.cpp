// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    auto arg = [](unsigned k) { return get_arg_val<uint32_t>(k); };
    const unsigned base = arg(0), lane = arg(1), part = arg(2), count = arg(6);
    const unsigned offset = part * 3264;
    auto address = [](unsigned xy, unsigned p) { return get_noc_addr(xy & 255, xy >> 8, p); };
    cb_wait_front(16, 3);
    const unsigned p = get_read_ptr(16);
    for (unsigned j = 0; j < count; ++j) {
        noc_async_write(p, address(arg(7 + j), base + lane * 16320 + offset), 3264);
    }
    // The local chip consumes exactly the same compressed bytes as its peers.
    noc_async_write(p, address(arg(5), arg(7 + count) + offset), 3264);
    noc_async_write_barrier();
    for (unsigned j = 0; j < count; ++j) {
        noc_semaphore_inc(address(arg(7 + j), arg(3)), 1);
    }
    noc_semaphore_inc(address(arg(5), arg(4)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(16, 3);
}
