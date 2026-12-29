// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Scatter a contiguous tensor to a page range, or sample the same range for audit.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    unsigned bytes = get_arg_val<uint32_t>(2), offset = get_arg_val<uint32_t>(3);
    unsigned count = get_arg_val<uint32_t>(4);
    unsigned pull = get_arg_val<uint32_t>(6), c = get_arg_val<uint32_t>(7);
    auto linear = TensorAccessor(a, get_arg_val<uint32_t>(0), bytes);
    auto pool = TensorAccessor(a, get_arg_val<uint32_t>(1), bytes);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    for (unsigned j = c; j < count; j += 64) {
        unsigned x = offset + j;
        auto l = get_noc_addr(j, linear), r = get_noc_addr(x, pool);
        noc_async_read(pull ? r : l, p, bytes);
        noc_async_read_barrier();
        noc_async_write(p, pull ? l : r, bytes);
        noc_async_write_barrier();
    }
}
