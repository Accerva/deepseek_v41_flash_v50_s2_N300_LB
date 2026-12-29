// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Chip p processes tree slot p for all four independent sequences.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto q = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    auto w = TensorAccessor(a, get_arg_val<uint32_t>(1), 64);
    auto qq = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    auto ww = TensorAccessor(a, get_arg_val<uint32_t>(3), 64);
    auto slot = get_arg_val<uint32_t>(4), c = get_arg_val<uint32_t>(5);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(slot * 16 + c, q), p, 2048);
    if (c < 4)
        noc_async_read(get_noc_addr(slot * 4 + c, w), p + 2048, 64);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(c, qq), 2048);
    if (c < 4)
        noc_async_write(p + 2048, get_noc_addr(c, ww), 64);
    noc_async_write_barrier();
}
