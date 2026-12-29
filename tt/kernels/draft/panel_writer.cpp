// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto panel = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto worker = get_arg_val<uint32_t>(1);
    const auto start = (worker / 4 * 5 + worker % 4) * 16;
    cb_wait_front(16, 16);
    const auto base = get_read_ptr(16);
    for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t i = (j + worker) % 16;
        noc_async_write(base + i * 2048, get_noc_addr(start + i, panel), 2048);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 16);
}
