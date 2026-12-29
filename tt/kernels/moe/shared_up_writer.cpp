// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto gate = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
    const auto up = TensorAccessor(args, get_arg_val<uint32_t>(1), 2048);
    auto col = get_arg_val<uint32_t>(2);
    cb_wait_front(16, 2);
    noc_async_write(get_read_ptr(16), get_noc_addr(col, gate), 2048);
    noc_async_write(get_read_ptr(16) + 2048, get_noc_addr(col, up), 2048);
    noc_async_write_barrier();
    cb_pop_front(16, 2);
}
