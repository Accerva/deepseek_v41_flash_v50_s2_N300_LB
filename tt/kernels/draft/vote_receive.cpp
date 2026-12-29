// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Resolve all eight equal-format votes. Preserve a second distinct root.
void kernel_main() {
    constexpr unsigned slot = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    auto pred = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    unsigned base = get_arg_val<uint32_t>(1);
    auto voted = (volatile tt_l1_ptr uint32_t *)get_arg_val<uint32_t>(2);
    auto x = (volatile tt_l1_ptr uint32_t *)base;
    auto out = (volatile tt_l1_ptr uint32_t *)(base + 512);
    noc_semaphore_wait(voted, 8);
    noc_semaphore_set(voted, 0);
    for (unsigned s = 0; s < 4; s++) {
        unsigned m = 0, mi = 0, n = 0, ni = 0;
        for (unsigned j = 0; j < 8; j++) {
            auto r = x + 16 * j + s;
            unsigned v = r[0], id = r[4] + 16160 * j;
            if (v > m || (v == m && id < mi)) {
                n = m;
                ni = mi;
                m = v;
                mi = id;
            } else if (slot == 0 && (v > n || (v == n && id < ni))) {
                n = v;
                ni = id;
            }
            if constexpr (slot == 0) {
                v = r[8];
                id = r[12] + 16160 * j;
                if (v > n || (v == n && id < ni)) {
                    n = v;
                    ni = id;
                }
            }
        }
        out[s] = mi;
        out[4 + s] = 0;
        out[8 + s] = ni;
        out[12 + s] = 0;
    }
    noc_async_write(base + 512, get_noc_addr(slot, pred), 32);
    if constexpr (slot == 0)
        noc_async_write(base + 544, get_noc_addr(5, pred), 32);
    noc_async_write_barrier();
}
