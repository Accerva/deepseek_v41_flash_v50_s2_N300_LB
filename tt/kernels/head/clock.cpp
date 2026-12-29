// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    auto t = get_timestamp();
    constexpr auto a = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    auto v = (volatile tt_l1_ptr uint32_t *)p;
    const auto page = get_arg_val<uint32_t>(1);
    v[0] = uint32_t(t);
    v[1] = uint32_t(t >> 32);
    v[2] = page;
    v[3] = 17018;
    noc_async_write(p, get_noc_addr(page, dst), 32);
    noc_async_write_barrier();
}
