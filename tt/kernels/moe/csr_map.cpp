// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// 16 owners sort disjoint expert ranges. Core 16 scans just 16 summaries.
// Output is the same sorted CSR in four pages. No scatter to shared DRAM.
void kernel_main() {
    constexpr bool draft = get_compile_time_arg_val(0);
    constexpr unsigned K = draft ? 8 : 16;
    constexpr unsigned S = draft ? 5 : 18;
    constexpr unsigned copies = draft ? 3 : 1;
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr unsigned off = a.next_compile_time_args_offset();
    constexpr unsigned done = get_compile_time_arg_val(off);
    constexpr unsigned ack = get_compile_time_arg_val(off + 1);
    auto flat = TensorAccessor(a, get_arg_val<uint32_t>(0), 1024);
    auto jobs = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned rank = get_arg_val<uint32_t>(draft ? 3 : 4), core = get_arg_val<uint32_t>(draft ? 4 : 5);
    if (core > K)
        return;
    const unsigned coord = get_arg_val<uint32_t>((draft ? 6 : 7) + K);
    cb_reserve_back(0, 1);
    unsigned p = get_write_ptr(0);
    auto summary = (volatile tt_l1_ptr uint32_t *)(p + 12288);
    auto out = (volatile tt_l1_ptr uint32_t *)(p + 4096);
    auto wait = [](unsigned addr, unsigned n) {
        auto w = (volatile tt_l1_ptr uint32_t *)addr;
        noc_semaphore_wait(w, n);
        noc_semaphore_set(w, 0);
    };
    if (core == K) {
        wait(done, K);
        unsigned num = 0, base = 0, tiles = 0, lane[4] = {};
        for (unsigned k = 0; k < K; k++) {
            auto z = summary + 8 * k;
            unsigned n = z[0], r = z[1];
            tiles += z[2];
            for (unsigned l = 0; l < 4; l++)
                lane[l] += z[3 + l];
            z[0] = num;
            z[1] = base;
            num += n;
            base += r;
            auto xy = get_arg_val<uint32_t>((draft ? 6 : 7) + k);
            noc_async_write(p + 12288 + 32 * k, get_noc_addr(xy & 255, xy >> 8, p + 12288), 32);
        }
        noc_async_write_barrier();
        for (unsigned k = 0; k < K; k++) {
            auto xy = get_arg_val<uint32_t>((draft ? 6 : 7) + k);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, ack), 1);
        }
        out[0] = num;
        out[1] = tiles;
        out[2] = base;
        out[7] = 0;
        for (unsigned l = 0; l < 4; l++)
            out[3 + l] = lane[l];
        wait(ack, K);
        for (unsigned j = 0; j < 4; j++)
            noc_async_write(p + 4096 + 1024 * j, get_noc_addr(j, jobs), 1024);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
    for (unsigned q = 0; q < 16; q++)
        noc_async_read(get_noc_addr(q * 11, flat), p + q * 256, 256);
    auto hdr = (volatile tt_l1_ptr uint16_t *)p;
    auto cnt = (volatile tt_l1_ptr uint32_t *)(p + 8192);
    auto entry = (volatile tt_l1_ptr uint32_t *)(p + 8448);
    auto tok = (volatile tt_l1_ptr uint8_t *)(p + 4096 + 1280);
    auto sc = (volatile tt_l1_ptr uint16_t *)(p + 4096 + 2048);
    for (unsigned j = 0; j < S; j++)
        cnt[j] = 0;
    unsigned nr = 0;
    const unsigned start = draft ? 32 * rank + core * S : 24 * core;
    noc_async_read_barrier();
    for (unsigned i = 0; i < 128; i++) {
        if constexpr (draft)
            if (hdr[16 * i] >= 128)
                continue;
        unsigned lane = 1u << (28 + (i >> 5));
#pragma GCC unroll 3
        for (unsigned j = 0; j < (draft ? 3 : 6); j++) {
            unsigned e = hdr[16 * i + j], slot = e - start;
            if constexpr (draft) {
                if (slot >= S || e - 32 * rank >= 32)
                    continue;
            } else {
                if (slot >= 24 || (e & 3) == rank)
                    continue;
                slot = slot - (slot >> 2) - ((e & 3) > rank);
            }
            cnt[slot] = (cnt[slot] + 1) | lane;
            entry[nr++] = slot | (i << 8) | (unsigned(hdr[16 * i + j + (draft ? 3 : 6)]) << 16);
        }
        if constexpr (draft)
            if (core == 32 / S && ((i / 8) & 3) == rank) {
                cnt[32 % S] = (cnt[32 % S] + 1) | lane;
                entry[nr++] = 32 % S | (i << 8) | (0x3f80u << 16);
            }
    }
    unsigned n = 0, tiles = 0, visits[4] = {};
    for (unsigned j = 0; j < S; j++) {
        unsigned h = cnt[j];
        if (!h)
            continue;
        n += copies;
        tiles += copies * (((h & 255) + 31) >> 5);
        for (unsigned l = 0; l < 4; l++)
            visits[l] += copies * ((h >> (28 + l)) & 1);
    }
    summary[0] = n;
    summary[1] = nr;
    summary[2] = tiles;
    for (unsigned l = 0; l < 4; l++)
        summary[3 + l] = visits[l];
    noc_async_write(p + 12288, get_noc_addr(coord & 255, coord >> 8, p + 12288 + 32 * core), 32);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(coord & 255, coord >> 8, done), 1);
    wait(ack, 1);
    unsigned left = summary[0], begin = summary[1], idx = left, base = begin;
    for (unsigned s = 0; s < S; s++) {
        unsigned h = cnt[s], len = h & 255;
        if (!len)
            continue;
        cnt[s] = base;
        for (unsigned k = 0; k < copies; k++)
            out[8 + idx++] = ((core * S + s) * copies + k) | (len << 9) | (base << 17) | (h & 0xf0000000u);
        base += len;
    }
    for (unsigned j = 0; j < nr; j++) {
        unsigned v = entry[j], ix = cnt[v & 255]++;
        tok[ix] = (v >> 8) & 127;
        sc[ix] = v >> 16;
    }
    if (n) {
        auto put = [&](unsigned at, unsigned bytes) {
            noc_async_write(p + 4096 + at, get_noc_addr(coord & 255, coord >> 8, p + 4096 + at), bytes);
        };
        put(32 + 4 * left, n * 4);
        put(1280 + begin, nr);
        put(2048 + begin * 2, nr * 2);
        noc_async_write_barrier();
    }
    noc_semaphore_inc(get_noc_addr(coord & 255, coord >> 8, ack), 1);
    noc_async_atomic_barrier();
}
