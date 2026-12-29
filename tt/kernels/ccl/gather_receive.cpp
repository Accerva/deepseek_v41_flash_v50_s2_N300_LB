// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    auto consume = [](unsigned packet, unsigned count) {
        auto *p = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_arg_val<uint32_t>(1 + packet));
        noc_semaphore_wait(p, count);
        noc_semaphore_set(p, 0);
    };
    const bool local = get_arg_val<uint32_t>(0);
    // Five local packers or one remote lane, signalled by its final fragment.
    // The remote sender has a fixed route and flushes before that increment.
    if (local)
        consume(0, 5);
    else
        consume(3, 1);
    for (unsigned group = 0; group < 5; ++group) {
        cb_reserve_back(0, 3);
        cb_push_back(0, 3);
    }
}
