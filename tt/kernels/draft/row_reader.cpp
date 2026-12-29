// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr unsigned width = get_compile_time_arg_val(0);
    auto sem = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(0);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    auto ones = (volatile tt_l1_ptr uint32_t *)get_write_ptr(1);
    auto eps = (volatile tt_l1_ptr uint16_t *)get_write_ptr(2);
    for (unsigned f = 0; f < 4; ++f)
        for (unsigned j = 0; j < 8; ++j)
            ones[128 * f + j] = 0x3f803f80u;
    for (unsigned r = 0; r < 32; ++r)
        eps[r / 16 * 512 + r % 16 * 16] = 0x1e3cu;  // Upper 16 bits of float(1e-20).
    cb_push_back(1, 1);
    cb_push_back(2, 1);
    cb_reserve_back(0, width);
    noc_semaphore_wait(sem, width == 40 ? 6 : 3);
    noc_semaphore_set(sem, 0);
    cb_push_back(0, width);
}
