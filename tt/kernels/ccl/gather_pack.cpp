// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// The preceding Dispatch program has consumed the flushed completion of
// each peer. Reconstruct three consecutive 2 KiB BF16 strips in CB0 directly
// from one or two of the L1 mailboxes in ascending nonlocal rank order.
void kernel_main() {
    auto arg = [](unsigned i) { return get_arg_val<uint32_t>(i); };
    const unsigned base = arg(0), xy = arg(1), bytes = arg(3);
    cb_reserve_back(0, 3);
    const unsigned p = get_write_ptr(0);
    noc_async_read(get_noc_addr(xy & 255, xy >> 8, base + arg(2)), p, bytes);
    if (bytes < 6144) {
        const unsigned next = arg(4);
        noc_async_read(get_noc_addr(next & 255, next >> 8, base + arg(5)), p + bytes, 6144 - bytes);
    }
    noc_async_read_barrier();
    cb_push_back(0, 3);
}
