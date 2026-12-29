// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
using Ptr = volatile tt_l1_ptr uint32_t *;
static inline uint32_t ordered(uint32_t x) { return x ^ (x & 32768 ? 65535 : 32768); }
static inline uint64_t addr(uint32_t core, uint32_t offset) {
    auto xy = get_arg_val<uint32_t>(5 + core);
    return get_noc_addr(xy & 255, xy >> 8, offset);
}
static inline void signal(uint32_t core, uint32_t id) { noc_semaphore_inc(addr(core, get_semaphore(id)), 1); }
static inline void wait_count(uint32_t id, uint32_t n) { noc_semaphore_wait_min((Ptr)get_semaphore(id), n); }
void kernel_main() {
    constexpr int group = get_compile_time_arg_val(0);
    constexpr uint32_t cap = get_compile_time_arg_val(1);
    constexpr uint32_t ratio = get_compile_time_arg_val(2);
    constexpr uint32_t K = 512;
    constexpr uint32_t n = 16 * ((cap + 16 * group - 1) / (16 * group));
    static_assert(n <= 544 && (group == 8 || group == 16));
    constexpr auto a = TensorAccessorArgs<3>();
    auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), cap * 2);
    auto dst = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    auto pos = TensorAccessor(a, get_arg_val<uint32_t>(2), 32);
    const uint32_t query = get_arg_val<uint32_t>(3), id = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    auto raw = p + 2304, ctrl = p + 3456;
    auto hist = p + 3584, mail = hist + 1024, sum = mail + 2048, total = sum + 128;
    auto cutoff = total + 1024, local = cutoff + 32, counts = local + 32;
    auto offsets = counts + 512, slot = offsets + 512, buf = slot + 32, joined = buf + 2240;
    auto h = (Ptr)hist, v = (Ptr)p;
    auto half = (volatile tt_l1_ptr uint16_t *)raw;
    const uint32_t base = id * n;
    noc_async_read(get_noc_addr(0, pos), ctrl, 32);
    if (base < cap)
        noc_async_read(get_noc_addr(query, src) + base * 2, raw, 2 * (base + n < cap ? n : cap - base));
#pragma GCC unroll 8
    for (int k = 0; k < 256; k++)
        h[k] = 0;
    noc_async_read_barrier();
    uint32_t limit = (*(Ptr)ctrl) / ratio;
    if (limit <= K)
        return;
    uint32_t live = base >= limit ? 0 : (base + n <= limit ? n : limit - base);
    for (uint32_t j = 0; j < live; j++) {
        uint32_t bits = ordered(half[j]);
        v[j] = bits;
        h[bits >> 8]++;
    }

    uint32_t threshold = 0, quota = K, above = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        // Eight reducers per query share the 256 bins.
        for (int k = 0; k < 8; k++)
            noc_async_write(hist + 128 * k, addr(k, mail + 128 * id), 128);
        noc_async_write_barrier();
        for (int k = 0; k < 8; k++)
            signal(k, 0);
        if (id < 8) {
            wait_count(0, (pass + 1) * group);
            auto m = (Ptr)mail;
            for (int k = 0; k < 32; k++) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int t = 0; t < group; t += 4) {
                    a0 += m[k + 32 * t];
                    a1 += m[k + 32 * t + 32];
                    a2 += m[k + 32 * t + 64];
                    a3 += m[k + 32 * t + 96];
                }
                ((Ptr)sum)[k] = (a0 + a1) + (a2 + a3);
            }
            noc_async_write(sum, addr(0, total + 128 * id), 128);
            noc_async_write_barrier();
            signal(0, 1);
        }
        if (!id) {
            wait_count(1, (pass + 1) * 8);
            for (int k = 255; k >= 0; k--) {
                uint32_t count = ((Ptr)total)[k];
                if (count >= quota) {
                    threshold |= uint32_t(k) << (pass ? 0 : 8);
                    break;
                }
                quota -= count;
            }
            *(Ptr)cutoff = threshold;
            for (int k = 1; k < group; k++)
                noc_async_write(cutoff, addr(k, cutoff), 4);
            noc_async_write_barrier();
            for (int k = 1; k < group; k++)
                signal(k, 2);
        } else {
            wait_count(2, pass + 1);
            threshold = *(Ptr)cutoff;
        }
        auto chosen = pass ? threshold & 255 : threshold >> 8;
        for (uint32_t k = chosen + 1; k < 256; k++)
            above += h[k];
        if (!pass) {
            for (int k = 0; k < 256; k++)
                h[k] = 0;
            for (uint32_t j = 0; j < live; j++) {
                uint32_t x = v[j];
                if ((x & 65280) == threshold)
                    h[x & 255]++;
            }
        }
    }

    // Global tie budget is assigned in increasing position order. Never
    // truncate a stripe before the threshold is known.
    ((Ptr)local)[0] = above;
    ((Ptr)local)[1] = h[threshold & 255];
    noc_async_write(local, addr(0, counts + id * 32), 8);
    noc_async_write_barrier();
    signal(0, 3);
    if (!id) {
        wait_count(3, group);
        uint32_t start = 0;
        for (int k = 0; k < group; k++) {
            uint32_t ties = ((Ptr)counts)[8 * k + 1];
            if (ties > quota)
                ties = quota;
            ((Ptr)offsets)[8 * k] = start;
            ((Ptr)offsets)[8 * k + 1] = ties;
            quota -= ties;
            start += ((Ptr)counts)[8 * k] + ties;
        }
        for (int k = 0; k < group; k++)
            noc_async_write(offsets + k * 32, addr(k, slot), 8);
        noc_async_write_barrier();
        for (int k = 0; k < group; k++)
            signal(k, 2);
    }
    wait_count(2, id == 0 ? 1 : 3);
    uint32_t offset = ((Ptr)slot)[0], ties = ((Ptr)slot)[1];
    // Match source and destination L1 alignment for an unaligned range.
    uint32_t out = buf + 4 * (offset % 8), used = 0;
    if (above + ties) {
        for (uint32_t j = 0; j < live; j++) {
            uint32_t bits = v[j];
            if (bits > threshold || (bits == threshold && ties)) {
                if (bits == threshold)
                    ties--;
                uint32_t ix = base + j;
                ((Ptr)out)[used++] = ix;
            }
        }
        if (used && offset + used <= K)
            noc_async_write(out, addr(0, joined + offset * 4), 4 * used);
        noc_async_write_barrier();
    }
    signal(0, 3);
    if (!id) {
        wait_count(3, 2 * group);
        noc_async_write(joined, get_noc_addr(query, dst), 4 * K);
        noc_async_write_barrier();
    }
}
