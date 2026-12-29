// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr bool reg = get_compile_time_arg_val(0);
    constexpr unsigned burst = get_compile_time_arg_val(1);
    static_assert(burst == 24 || burst == 48);
    constexpr auto a = TensorAccessorArgs<2>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 576);
    const auto jobs = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned core = get_arg_val<uint32_t>(3), pair = core / 2;
    cb_reserve_back(6, 1);
    auto p = get_write_ptr(6);
    for (unsigned j = 0; j < 4; j++)
        noc_async_read(get_noc_addr(j, jobs), p + j * 1024, 1024);
    auto h = (volatile tt_l1_ptr uint32_t *)p;
    auto plan = (volatile tt_l1_ptr uint32_t *)(p + 4096);
    auto next = (volatile tt_l1_ptr uint16_t *)(p + 5760);
    auto offset = (volatile tt_l1_ptr uint16_t *)(p + 6400);
    unsigned heads[12] = {}, load[32] = {};
    noc_async_read_barrier();
    unsigned base = h[0], issued = h[1], take = 0, idx = 0;
    // LPT by number of 32-row tiles. Restrict multi-tile work to the
    // upper half of the grid when the 4K follower retains KV below it.
    for (unsigned j = 0; j < base; j++) {
        unsigned v = h[8 + j], len = (v >> 9) & 255, cost = (len + 31) / 32;
        offset[j] = idx;
        if constexpr (reg) {
            for (unsigned t = 0; t < 4; t++)
                idx += (v >> (28 + t)) & 1;
        } else
            idx += cost;
        unsigned bin = cost > 1 ? 7 + cost : (len + 3) / 4;
        next[j] = heads[bin];
        heads[bin] = j + 1;
    }
    unsigned light = 0;
    for (unsigned bin = 11; bin != 0; --bin) {
        unsigned cost = bin > 8 ? bin - 7 : 1;
        for (unsigned pos = heads[bin]; pos; pos = next[pos - 1]) {
            unsigned j = pos - 1;
            auto pair5 = [](unsigned k) { return (k & 32) ? 31 - k % 32 : k % 32; };
            unsigned g = pair5(light);
            if (cost > 1 && g < 16)
                g = 16;
            // Each pair gets the next lightest slot, never splits its weights.
            if (cost > 1) {
                for (unsigned x = 16; x < 32; x++)
                    if (load[x] < load[g])
                        g = x;
            } else {
                while (load[g] > light / 32) {
                    ++light;
                    g = pair5(light);
                }
            }
            // Reverse the order of the next block of singles. This alternates
            // expensive and cheap row buckets without fragmenting an expert.
            load[g] += cost;
            if (cost == 1)
                ++light;
            if (g != pair)
                continue;
            unsigned v = h[8 + j], len = (v >> 9) & 255;
            for (unsigned k = 0; k < cost; k++) {
                unsigned count = len > 32 ? 32 : len;
                plan[1 + 2 * take] = (v & 511) | (count << 9) | ((((v >> 17) & 1023) + k * 32) << 17);
                if constexpr (reg)
                    plan[2 + 2 * take] = offset[j] | (v & 0xf0000000u) | ((k == 0) << 16) | ((k + 1 == cost) << 17);
                else
                    plan[2 + 2 * take] = offset[j] + k;
                ++take;
                len -= count;
            }
        }
    }
    plan[0] = take | (base << 16);
    cb_push_back(6, 1);
    unsigned prev = ~0u;
    for (unsigned i = 0; i < take; i++) {
        unsigned v = plan[1 + 2 * i], s = v & 511;
        if (!(core & 1)) {
            cb_reserve_back(4, 1);
            auto tile = (volatile tt_l1_ptr uint32_t *)get_write_ptr(4);
            auto score = (volatile tt_l1_ptr uint16_t *)(p + 2048);
            for (unsigned j = 0; j < 32; j++) {
                unsigned wgt = j < ((v >> 9) & 255) ? score[(v >> 17) + j] * 65537u : 0;
                unsigned off = (j / 16) * 256 + (j % 16) * 8;
#pragma GCC unroll 8
                for (unsigned t = 0; t < 8; t++)
                    tile[off + t] = tile[off + t + 128] = wgt;
            }
            cb_push_back(4, 1);
        }
        if (s == prev) {
            cb_reserve_back(1, 480);
            cb_push_back(1, 480);
            continue;
        }
        prev = s;
        unsigned row = (2 * s + (core & 1)) * 480;
        unsigned phys = row;
        for (unsigned k = 0; k < 480; k += burst) {
            cb_reserve_back(1, burst);
            unsigned ptr = get_write_ptr(1);
            for (unsigned t = 0; t < burst; t++) {
                noc_async_read(get_noc_addr(phys, w), ptr + 576 * t, 576);
                ++phys;
            }
            noc_async_read_barrier();
            cb_push_back(1, burst);
        }
    }
}
