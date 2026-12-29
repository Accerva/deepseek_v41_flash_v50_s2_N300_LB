// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One hardware-local, demand-filled W2 cache per 4 output columns.
// Do not touch the persistent KV or its mirror [384,538) KiB.
// 56 blocks below KV, 14 above the mirror after W13 completes, 10 on
// the unused second gate. The last lane consumer releases each block.
void kernel_main() {
    constexpr unsigned pool = get_compile_time_arg_val(0);
    constexpr unsigned spare = get_compile_time_arg_val(1);
    static_assert(get_compile_time_arg_val(2) == 0);
    constexpr auto a = TensorAccessorArgs<3>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 576);
    const auto jobs = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned core = get_arg_val<uint32_t>(2);
    cb_reserve_back(2, 1);
    auto p = get_write_ptr(2);
    for (unsigned j = 0; j < 2; j++)
        noc_async_read(get_noc_addr(j, jobs), p + j * 1024, 1024);
    auto h = (volatile tt_l1_ptr uint32_t *)p;
    auto cache = (volatile tt_l1_ptr uint32_t *)(p + 2048);
    noc_async_read_barrier();
    unsigned slots = h[0];
    auto free_addr = (volatile tt_l1_ptr uint32_t *)(p + 3200);
    unsigned used = 0, free_count = 0;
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
                noc_async_read(get_noc_addr(pos), buf, 6912);
                noc_async_read_barrier();
                if (!(lanes & future))
                    free_addr[free_count++] = pos;
            } else {
                unsigned row = (entry & 511) * 480 + core * 4;
                if ((lanes & future) && (free_count || used < 80)) {
                    if (free_count)
                        pos = free_addr[--free_count];
                    else {
                        pos = used < 56   ? pool + 6912 * used
                              : used < 70 ? pool + 544 * 1024 + 6912 * (used - 56)
                                          : spare + 6912 * (used - 70);
                        ++used;
                    }
                    cache[j] = pos;
                }
                unsigned dst = pos ? pos : buf;
                for (unsigned k = 0; k < 3; k++) {
                    unsigned s = row + k * 160;
#pragma GCC unroll 4
                    for (unsigned l = 0; l < 4; l++) {
                        noc_async_read(get_noc_addr(s, w), dst + (k * 4 + l) * 576, 576);
                        ++s;
                    }
                }
                noc_async_read_barrier();
                if (pos) {
                    noc_async_read(get_noc_addr(pos), buf, 6912);
                    noc_async_read_barrier();
                }
            }
            cb_push_back(1, 12);
        }
    }
}
