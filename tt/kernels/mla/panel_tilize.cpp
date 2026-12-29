// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(0, 16);
    tilize_init(0, 16, 16);
    for (uint32_t i = 0; i < rows; i++) {
        cb_wait_front(0, 16);
        cb_reserve_back(16, 16);
        tilize_block(0, 16, 16);
        cb_pop_front(0, 16);
        cb_push_back(16, 16);
    }
}
