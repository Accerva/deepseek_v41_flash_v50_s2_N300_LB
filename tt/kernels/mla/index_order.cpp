// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Source is [chip, group, id]. Consumer expects [group, chip, id].
void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const uint32_t q = get_arg_val<uint32_t>(2);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(q % 8 * groups + q / 8, src), p, 2048);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(q, dst), 2048);
    noc_async_write_barrier();
}
