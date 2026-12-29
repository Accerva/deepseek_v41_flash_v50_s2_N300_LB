// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Read the requested generation once. The upload queue publishes the
// 64-byte ready word only after the complete remote data DMA is ordered.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto request = TensorAccessor(a, get_arg_val<uint32_t>(0), 64);
    const auto ready = TensorAccessor(a, get_arg_val<uint32_t>(1), 64);
    const auto error = TensorAccessor(a, get_arg_val<uint32_t>(2), 64);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    auto words = (volatile tt_l1_ptr uint32_t *)p;
    noc_async_read(get_noc_addr(0, request), p, 64);
    noc_async_read_barrier();
    uint32_t expected = words[0];
    for (uint32_t it = 0; it < 2000000; it++) {
        noc_async_read(get_noc_addr(0, ready), p + 64, 64);
        noc_async_read_barrier();
        if (words[16] == expected)
            return;
    }
    words[1] = get_arg_val<uint32_t>(3);
    words[2] = words[16];
    noc_async_write(p, get_noc_addr(0, error), 64);
    noc_async_write_barrier();
}
