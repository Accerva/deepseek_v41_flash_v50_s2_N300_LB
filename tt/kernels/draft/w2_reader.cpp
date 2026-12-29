// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Short history. Workers 0..31 preserve [128,640) KiB throughout W2.
// Banks 48..63 receive at most 4 waves x 8 sources x 4 KiB below 256 KiB.
// Two W2 workers share each such bank, in disjoint 192 KiB intervals.
void kernel_main() {
    constexpr unsigned pool = get_compile_time_arg_val(0);
    constexpr unsigned spare = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 576);
    const auto jobs = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned core = get_arg_val<uint32_t>(2), xy = get_arg_val<uint32_t>(3);
    cb_reserve_back(2, 1);
    cb_reserve_back(7, 1);
    unsigned p = get_write_ptr(2), tmp = get_write_ptr(7);
    for (unsigned j = 0; j < 2; j++)
        noc_async_read(get_noc_addr(j, jobs), p + j * 1024, 1024);
    auto h = (volatile tt_l1_ptr uint32_t *)p;
    auto cache = (volatile tt_l1_ptr uint32_t *)(p + 2048);
    auto available = (volatile tt_l1_ptr uint32_t *)(p + 3200);
    noc_async_read_barrier();
    constexpr unsigned ext = 0x80000000u;
    unsigned remote = pool + 256 * 1024 + (core & 1) * 192 * 1024;
    unsigned slots = h[0], used = 0, nfree = 0;
    for (unsigned t = 0; t < 4; t++) {
        const unsigned bit = 1u << ((t + core) % 4);
        unsigned future = 0;
        for (unsigned v = t + 1; v < 4; v++)
            future |= 1u << ((v + core) % 4);
        for (unsigned j = 0; j < slots; j++) {
            unsigned entry = h[8 + j], lanes = entry >> 28;
            if (!t)
                cache[j] = 0;
            if (!(lanes & bit))
                continue;
            cb_reserve_back(1, 12);
            unsigned buf = get_write_ptr(1), pos = cache[j];
            if (pos) {
                auto from = (pos & ext) ? get_noc_addr(xy & 255, xy >> 8, pos & ~ext) : get_noc_addr(pos);
                noc_async_read(from, buf, 6912);
                noc_async_read_barrier();
                if (!(lanes & future))
                    available[nfree++] = pos;
            } else {
                unsigned row = (entry & 511) * 480 + core * 4;
                if ((lanes & future) && (nfree || used < 64)) {
                    if (nfree)
                        pos = available[--nfree];
                    else {
                        pos = (core >= 32 || used < 18) ? pool + 6912 * used
                              : used < 28               ? spare + 6912 * (used - 18)
                              : used < 36               ? tmp + 6912 * (used - 28)
                                                        : ext | (remote + 6912 * (used - 36));
                        ++used;
                    }
                    cache[j] = pos;
                }
                for (unsigned k = 0; k < 3; k++) {
                    unsigned s = row + k * 160;
#pragma GCC unroll 4
                    for (unsigned l = 0; l < 4; l++) {
                        noc_async_read(get_noc_addr(s, w), buf + (k * 4 + l) * 576, 576);
                        ++s;
                    }
                }
                noc_async_read_barrier();
                if (pos & ext) {
                    noc_async_write(buf, get_noc_addr(xy & 255, xy >> 8, pos & ~ext), 6912);
                    noc_async_write_barrier();
                } else if (pos) {
                    noc_async_read(get_noc_addr(buf), pos, 6912);
                    noc_async_read_barrier();
                }
            }
            cb_push_back(1, 12);
        }
    }
}
