// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
static inline uint32_t score_order(uint32_t x) {
    if (!(x << 1))
        x = 0;
    return x & 0x80000000u ? ~x : x ^ 0x80000000u;
}
void kernel_main() {
    constexpr bool root = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    auto dst = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    unsigned core = get_arg_val<uint32_t>(1), base = get_arg_val<uint32_t>(2);
    unsigned sem = get_arg_val<uint32_t>(3), xy = get_arg_val<uint32_t>(4);
    unsigned best[4] = {}, idx[4] = {}, second[4] = {}, other[4] = {};
    for (unsigned t = core; t < 505; t += 64) {
        cb_wait_front(16, 1);
        auto x = (volatile tt_l1_ptr uint32_t *)get_read_ptr(16);
        for (unsigned s = 0; s < 4; s++) {
            unsigned m = best[s], mi = idx[s], n = second[s], ni = other[s];
            // Increasing token IDs make strict comparison sufficient here.
            for (unsigned f = 0; f < 2; f++) {
                auto row = x + s * 16 + f * 256;
#pragma GCC unroll 4
                for (unsigned j = 0; j < 16; j++) {
                    unsigned v = score_order(row[j]);
                    if (v > m) {
                        n = m;
                        ni = mi;
                        m = v;
                        mi = t * 32 + f * 16 + j;
                    } else if (root && v > n) {
                        n = v;
                        ni = t * 32 + f * 16 + j;
                    }
                }
            }
            best[s] = m;
            idx[s] = mi;
            second[s] = n;
            other[s] = ni;
        }
        cb_pop_front(16, 1);
    }
    cb_reserve_back(3, 1);
    auto p = get_write_ptr(3);
    auto out = (volatile tt_l1_ptr uint32_t *)p;
    for (unsigned s = 0; s < 4; s++) {
        out[s] = best[s];
        out[4 + s] = idx[s];
        out[8 + s] = second[s];
        out[12 + s] = other[s];
    }
    // A single chip-local gather in the first 4 KiB of the idle scratch pool.
    // The global semaphore is shared with W13 and drained before returning.
    noc_async_write(p, get_noc_addr(xy & 255, xy >> 8, base + 64 * core), 64);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, sem), 1);
    noc_async_atomic_barrier();
    if (core)
        return;
    auto ready = (volatile tt_l1_ptr uint32_t *)sem;
    noc_semaphore_wait(ready, 64);
    noc_semaphore_set(ready, 0);
    auto z = (volatile tt_l1_ptr uint32_t *)base;
    for (unsigned s = 0; s < 4; s++) {
        unsigned m = 0, mi = 0, n = 0, ni = 0;
        for (unsigned j = 0; j < 64; j++) {
            auto r = z + 16 * j + s;
            unsigned v = r[0], id = r[4];
            if (v > m || (v == m && id < mi)) {
                n = m;
                ni = mi;
                m = v;
                mi = id;
            } else if (root && (v > n || (v == n && id < ni))) {
                n = v;
                ni = id;
            }
            if constexpr (root) {
                v = r[8];
                id = r[12];
                if (v > n || (v == n && id < ni)) {
                    n = v;
                    ni = id;
                }
            }
        }
        out[s] = m;
        out[4 + s] = mi;
        out[8 + s] = n;
        out[12 + s] = ni;
    }
    for (unsigned i = 16; i < 32; i++)
        out[i] = 0;
    noc_async_write(p, get_noc_addr(0, dst), 128);
    noc_async_write_barrier();
}
