// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// 8 segments per query. No inter-query synchronization. All workers use
// CB0 at the same offset. Window tilizers have disjoint core ranges.
using IndexWords = volatile tt_l1_ptr uint32_t *;
static inline unsigned score_key(unsigned x) { return x ^ ((x & 32768) ? 65535 : 32768); }
void kernel_main() {
    constexpr unsigned S = get_compile_time_arg_val(0), N = get_compile_time_arg_val(1);
    constexpr unsigned K = get_compile_time_arg_val(2), F = 8, M = N / F;
    constexpr auto a = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), N * 2);
    const auto par = TensorAccessor(b, get_arg_val<uint32_t>(1), S == 1 ? N / 8 : N * 4);
    const auto dst = TensorAccessor(c, get_arg_val<uint32_t>(2), K * 4);
    auto q = get_arg_val<uint32_t>(3);
    auto meta = TensorAccessor(a, get_arg_val<uint32_t>(4), 32);
    auto stride = get_arg_val<uint32_t>(5), r = get_arg_val<uint32_t>(6);
    auto lane = get_arg_val<uint32_t>(7), xy = get_arg_val<uint32_t>(8);
    cb_reserve_back(0, 1);
    unsigned p = get_write_ptr(0);
    noc_async_read(get_noc_addr(q, meta), p, 32);
    noc_async_read(get_noc_addr(q, src) + lane * M * 2, p + 32 + (lane * M * 2 % 32), M * 2);
    if constexpr (S == 1)
        noc_async_read(get_noc_addr(q, par), p + 1056, N / 8);
    else
        noc_async_read(get_noc_addr(q, par) + lane * M * 4, p + 1056 + (lane * M * 4 % 32), M * 4);
    noc_async_read_barrier();
    unsigned bp = ((IndexWords)p)[7];
    if (bp < 4096 || bp > 4208)
        bp = 4096;
    unsigned start = (q * stride + stride / 2 - 4096 / r) / 32, end = start + bp / r / 32;
    auto raw = (volatile tt_l1_ptr uint16_t *)(p + 32 + (lane * M * 2 % 32));
    IndexWords parent = (IndexWords)(p + 1056 + (S == 1 ? 0 : lane * M * 4 % 32));
    // Keep positive and masked keys in stable source order, on separate
    // ends of the segment. Only positive keys have to cross the NoC for S2.
    constexpr unsigned pitch = (M + 8) * 4;
    unsigned loc = p + 2048 + lane * pitch;
    IndexWords tile = (IndexWords)loc;
    unsigned n = 0, tail = M + 1;
    if constexpr (S == 1) {
        // S0 emits unique SBs. The baseline mask admits <=131 blocks,
        // strictly fewer than K in all supported shapes. The cut is zero.
        static_assert(S != 1 || K > 131);
        for (unsigned j = 0; j < M; j += 32) {
            unsigned block = parent[(lane * M + j) / 32] * 32;
            if (block >= end || block + 32 <= start) {
#pragma GCC unroll 8
                for (unsigned t = 0; t < 32; t++)
                    tile[--tail] = block + t;
            } else {
                for (unsigned t = 0; t < 32; t++) {
                    unsigned id = block + t;
                    if (id >= start && id < end && score_key(raw[j + t]))
                        tile[++n] = id;
                    else
                        tile[--tail] = id;
                }
            }
        }
    } else {
        for (unsigned j = 0; j < M; j++) {
            unsigned id = parent[j];
            if (id >= start && id < end) {
                unsigned k = score_key(raw[j]);
                if (k)
                    tile[++n] = (k << 16) | id;
            }
        }
    }
    tile[0] = n;
    if (lane) {
        noc_async_write(loc, get_noc_addr(xy & 255, xy >> 8, loc), S == 1 ? pitch : ((n + 8) & ~7u) * 4);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        return;
    }
    noc_semaphore_wait_min((IndexWords)get_semaphore(0), F - 1);
    unsigned dest = p + 2048 + F * pitch;
    auto out = (IndexWords)dest;
    unsigned written = 0;
    if constexpr (S == 1) {
        for (unsigned j = 0; j < F; j++) {
            IndexWords t = (IndexWords)(loc + j * pitch);
            unsigned last = t[0];
            for (unsigned k = 1; k <= last; k++)
                out[written++] = t[k];
        }
        for (unsigned j = 0; j < F && written < K; j++) {
            IndexWords t = (IndexWords)(loc + j * pitch);
            unsigned count = M - t[0];
            if (count > K - written)
                count = K - written;
#pragma GCC unroll 8
            for (unsigned k = 0; k < count; k++)
                out[written + k] = t[M - k];
            written += count;
        }
    } else {
        // S2 positives are unique real pages. Find the cut with two
        // 8-bit radix passes, then emit >cut followed by ==cut in input order.
        IndexWords hi = (IndexWords)p, lo = (IndexWords)(p + 1024);
        IndexWords live = (IndexWords)(dest + 64);
#pragma GCC unroll 8
        for (unsigned k = 0; k < 256; k++) {
            hi[k] = 0;
            lo[k] = 0;
        }
        unsigned len = 0;
        for (unsigned j = 0; j < F; j++) {
            IndexWords t = (IndexWords)(loc + j * pitch);
            unsigned last = t[0];
            for (unsigned k = 1; k <= last; k++) {
                unsigned v = t[k];
                live[len++] = v;
                hi[v >> 24]++;
            }
        }
        unsigned cut = 0;
        if (len >= K) {
            unsigned h = 255, l = 255, need = K;
            while (hi[h] < need)
                need -= hi[h--];
            for (unsigned k = 0; k < len; k++)
                if ((live[k] >> 24) == h)
                    lo[(live[k] >> 16) & 255]++;
            while (lo[l] < need)
                need -= lo[l--];
            cut = h * 256 + l;
        }
        for (unsigned j = 0; j < len; j++)
            if ((live[j] >> 16) > cut)
                out[written++] = live[j] & 65535;
        if (cut) {
            for (unsigned j = 0; j < len && written < K; j++)
                if ((live[j] >> 16) == cut)
                    out[written++] = live[j] & 65535;
        } else {
            // Exact zero-key fill also covers an all-masked query.
            noc_async_read(get_noc_addr(q, par), p + 2048, K * 4);
            noc_async_read(get_noc_addr(q, src), p + 2048 + K * 4, K * 2);
            noc_async_read_barrier();
            for (unsigned j = 0; j < K && written < K; j++) {
                unsigned id = ((IndexWords)(p + 2048))[j];
                unsigned k = score_key(((volatile tt_l1_ptr uint16_t *)(p + 2048 + K * 4))[j]);
                if (id < start || id >= end || !k)
                    out[written++] = id;
            }
        }
    }
    noc_async_write(dest, get_noc_addr(q, dst), K * 4);
    noc_async_write_barrier();
}
