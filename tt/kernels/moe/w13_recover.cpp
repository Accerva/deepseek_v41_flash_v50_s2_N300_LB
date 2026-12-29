// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One logical page, sharded over TP8. The repair source is reconstructed
// independently from the sealed, unpermuted CPU pack. No scalar patching.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 576);
    const auto dst = TensorAccessor(b, get_arg_val<uint32_t>(1), 576);
    const unsigned page = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, src), p, 576);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(page, dst), 576);
    noc_async_write_barrier();
}
