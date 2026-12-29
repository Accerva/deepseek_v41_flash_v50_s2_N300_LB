// SPDX-License-Identifier: Apache-2.0
// Writes 64 tilized BF16 tiles (4 x 16 tiles) from CB 16 -> `win_tiled[seq]` in DRAM!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a_out = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(a_out, get_arg_val<uint32_t>(0), 2048);
    const uint32_t seq = get_arg_val<uint32_t>(1);

    for (uint32_t b = 0; b < 4u; ++b) {
        cb_wait_front(16, 16);
        const uint32_t src = get_read_ptr(16);
        const uint32_t dst_base = seq * 64u + b * 16u;
        for (uint32_t t = 0; t < 16u; ++t) {
            noc_async_write(src + t * 2048u, get_noc_addr(dst_base + t, out_acc), 2048);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 16);
    }
}
