// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// One 32 x 512 committed block per worker. The ring is keyed by host slot,
// and each sequence owns four blocks followed by the provisional block.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto ctl = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    const auto ring = TensorAccessor(b, get_arg_val<uint32_t>(1), 1024);
    const auto worker = get_arg_val<uint32_t>(2);
    cb_reserve_back(2, 1);
    const auto p = get_write_ptr(2);
    noc_async_read(get_noc_addr(0, ctl), p, 128);
    noc_async_read_barrier();
    const uint32_t slot = ((volatile tt_l1_ptr uint32_t *)p)[worker / 4] % 8;
    const uint32_t start = slot * 128 + (worker % 4) * 32;
    cb_reserve_back(0, 16);
    const auto base = get_write_ptr(0);
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t i = (j + worker) % 32;
        noc_async_read(get_noc_addr(start + i, ring), base + i * 1024, 1024);
    }
    noc_async_read_barrier();
    cb_push_back(0, 16);
}
