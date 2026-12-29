// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Gamma stays in the native BF16 layout. Only row zero is consumed.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto q = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto k = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const unsigned lane = get_arg_val<uint32_t>(2);
    cb_reserve_back(1, 7);
    for (unsigned j = 0; j < 7; ++j) {
        const unsigned t = 7 * lane + j;
        const auto src = t < 40 ? get_noc_addr(t, q) : get_noc_addr(t - 40, k);
        noc_async_read(src, get_write_ptr(1) + j * 2048, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(1, 7);
}
