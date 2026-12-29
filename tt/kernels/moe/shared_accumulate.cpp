// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Shared W2 multiplies 32 rows once. Each group of eight goes to the owning
// rank's eight rows of a separate zero-initialized EP32 accumulator.
void kernel_main() {
    const auto seed = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(2), 2048);
    const auto col = get_arg_val<uint32_t>(1) * 4;
    const auto rank = get_arg_val<uint32_t>(3);
    cb_wait_front(16, 4);
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t lane = 0; lane < 4; lane++) {
            auto dst = get_noc_addr(lane * 160 + col + j, seed) + (rank / 2) * 1024 + (rank % 2) * 256;
            auto src = get_read_ptr(16) + j * 2048 + (lane / 2) * 1024 + (lane % 2) * 256;
            noc_async_write(src, dst, 256);
            noc_async_write(src + 512, dst + 512, 256);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(16, 4);
}
