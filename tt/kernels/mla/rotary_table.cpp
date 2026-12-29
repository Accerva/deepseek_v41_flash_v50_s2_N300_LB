// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One row of 32 position offsets selects 128 tiled 32x32 quadrants.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto ctl = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    auto bank = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    auto out = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    uint32_t core = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(1, ctl), p, 128);
    noc_async_read_barrier();
    uint32_t base = (((volatile tt_l1_ptr uint32_t *)p)[core / 2] & 255) * 4 + (core % 2) * 2;
    noc_async_read(get_noc_addr(base, bank), p, 2048);
    noc_async_read(get_noc_addr(base + 1, bank), p + 2048, 2048);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(core * 2, out), 2048);
    noc_async_write(p + 2048, get_noc_addr(core * 2 + 1, out), 2048);
    noc_async_write_barrier();
}
