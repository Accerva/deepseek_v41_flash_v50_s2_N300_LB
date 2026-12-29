// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
void kernel_main() {
    compute_kernel_hw_startup(1, 16);
    tilize_init(1, 2, 16);
    for (uint32_t i = 0; i < 5; i++) {
        cb_wait_front(1, 2);
        cb_reserve_back(16, 2);
        tilize_block(1, 2, 16);
        cb_pop_front(1, 2);
        cb_push_back(16, 2);
    }
}
