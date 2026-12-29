// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr unsigned width = get_compile_time_arg_val(0);
    const auto signal = get_arg_val<uint32_t>(0);
    cb_wait_front(16, 1);
    for (unsigned j = 0; j < (width == 40 ? 6u : 3u); ++j) {
        const auto xy = get_arg_val<uint32_t>(1 + j);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, signal), 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(16, 1);
}
