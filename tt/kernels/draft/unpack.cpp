// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 1280);
    const auto emb = TensorAccessor(a, get_arg_val<uint32_t>(1), 1280);
    const auto ids = TensorAccessor(a, get_arg_val<uint32_t>(2), 128);
    const auto anc = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    auto j = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(j < 20 && j % 5 == 0 ? j / 5 : 4, src), p, 1280);
    if (j == 0)
        noc_async_read(get_noc_addr(5, src), p + 1280, 288);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(j, emb), 1280);
    if (j == 0) {
        noc_async_write(p + 1280, get_noc_addr(0, ids), 128);
        noc_async_write(p + 1408, get_noc_addr(1, ids), 128);
        noc_async_write(p + 1536, get_noc_addr(0, anc), 32);
    }
    noc_async_write_barrier();
}
