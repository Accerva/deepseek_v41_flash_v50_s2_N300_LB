// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One worker per cache. The path is increasing, so earlier destinations can
// never overwrite later sources (including across a window ring wrap).
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto res = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    auto pos = TensorAccessor(a, get_arg_val<uint32_t>(1), 32);
    auto dst = TensorAccessor(a, get_arg_val<uint32_t>(2), 1024);
    unsigned cap = get_arg_val<uint32_t>(3), r = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, res), p, 32);
    noc_async_read(get_noc_addr(0, pos), p + 32, 32);
    noc_async_read_barrier();
    auto w = (volatile tt_l1_ptr uint32_t *)p;
    for (unsigned s = 0; s < 4; s++) {
        unsigned h = w[2 * s], n = h >> 24, bp = w[8 + s] - n;
        if (bp < 4096 || bp > 4208 || n > 8)
            continue;
        for (unsigned j = 1; j < n; j++) {
            unsigned slot = (h >> (3 * j)) & 7;
            if (slot == j || (r == 2 && !((bp + j) & 1)))
                continue;
            unsigned src = r ? cap - 8 + slot : (bp + slot) % cap;
            unsigned to = r ? (bp + j) / r : (bp + j) % cap;
            noc_async_read(get_noc_addr(s * cap + src, dst), p + 64, 1024);
            noc_async_read_barrier();
            noc_async_write(p + 64, get_noc_addr(s * cap + to, dst), 1024);
            noc_async_write_barrier();
        }
    }
}
