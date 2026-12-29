// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One core per layer. Target ring snapshots occupy 40 x 4 x 136 pages.
// The three draft snapshots follow, with 4 x 128 pages per layer.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto ring = TensorAccessor(a, get_arg_val<uint32_t>(0), 1024);
    const auto backup = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned base = get_arg_val<uint32_t>(2), len = get_arg_val<uint32_t>(3);
    unsigned mask = get_arg_val<uint32_t>(4), save = get_arg_val<uint32_t>(5);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    for (unsigned s = 0; s < 4; s++)
        if (mask & (1u << s)) {
            for (unsigned j = 0; j < len; j += 8) {
                unsigned q = s * len + j;
                for (unsigned k = 0; k < 8; k++) {
                    auto src = save ? get_noc_addr(q + k, ring) : get_noc_addr(base + q + k, backup);
                    noc_async_read(src, p + 1024 * k, 1024);
                }
                noc_async_read_barrier();
                for (unsigned k = 0; k < 8; k++) {
                    auto dst = save ? get_noc_addr(base + q + k, backup) : get_noc_addr(q + k, ring);
                    noc_async_write(p + 1024 * k, dst, 1024);
                }
                noc_async_write_barrier();
            }
        }
}
