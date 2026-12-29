// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<1>();
    unsigned j = get_arg_val<uint32_t>(1);
    auto y = TensorAccessor(a, get_arg_val<uint32_t>(2), 1280);
    cb_wait_front(22, 2);
    auto p = get_read_ptr(22);
    for (unsigned t = 0; t < 2; t++)
        for (unsigned i = 0; i < 32; i++) {
            auto src = p + 2048 * t + (i / 16) * 1024 + (i % 16) * 32;
            auto dst = get_noc_addr(i, y) + j * 128 + t * 64;
            noc_async_write(src, dst, 32);
            noc_async_write(src + 512, dst + 32, 32);
        }
    noc_async_write_barrier();
    cb_pop_front(22, 2);
}
