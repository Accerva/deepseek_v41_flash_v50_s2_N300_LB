// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
using halfptr = volatile tt_l1_ptr uint16_t *;
using byteptr = volatile tt_l1_ptr uint8_t *;
static inline int ordered(unsigned v) { return (v & 32768) ? -int(v & 32767) : int(v); }
static inline unsigned rnd(unsigned v, unsigned shift) {
    if (shift >= 31)
        return 0;
    return (v + ((1u << (shift - 1)) - 1u) + ((v >> shift) & 1u)) >> shift;
}
static inline int scaled(unsigned v, unsigned e) {
    int gap = int(e) - int((v >> 7) & 255);
    if (gap > 16 || !(v & 32767))
        return 0;
    int m = ((128 + (v & 127)) << 9) >> gap;
    return (v & 32768) ? -m : m;
}
static inline unsigned bf(int m, unsigned e) {
    if (!m)
        return 0;
    unsigned sign = m < 0 ? 32768 : 0;
    unsigned x = m < 0 ? -m : m;
    while (x < 65536 && e > 1) {
        x <<= 1;
        e--;
    }
    if (x >= 131072) {
        x >>= 1;
        e++;
    }
    return sign | (((e - 1) << 7) + rnd(x, 9));
}
// A shared exponent covers one dimension and a 16-position face row.
// Keep all 16 unquantized inputs to avoid chaining quantization error.
static inline void flush(halfptr raw, unsigned col, byteptr tile) {
    constexpr unsigned first = get_compile_time_arg_val(2) * 16;
    for (unsigned d = first; d < first + 16; d++) {
        unsigned off = (d / 16 * 2 + col / 16) * 16 + d % 16;
        unsigned mx = 0;
#pragma GCC unroll 4
        for (unsigned j = 0; j < 16; j++) {
            unsigned v = raw[32 * j + d] & 32767;
            if (v > mx)
                mx = v;
        }
        unsigned E = (mx >> 7) + ((mx & 127) == 127);
        tile[off] = E;
#pragma GCC unroll 4
        for (unsigned j = 0; j < 16; j++) {
            unsigned v = raw[32 * j + d], e = (v >> 7) & 255;
            unsigned q = e ? rnd(128 + (v & 127), E - e + 1) : 0;
            tile[64 + off * 16 + j] = q ? (q | ((v >> 8) & 128)) : 0;
        }
    }
}
void kernel_main() {
    // The two DM processors own disjoint 16-dimensional faces. Position
    // and receipt are read-only. Each DMA below is an aligned multiple of
    // 32 bytes and each destination belongs to one processor for the whole call.
    constexpr unsigned face = get_compile_time_arg_val(2);
    static_assert(face < 2);
    constexpr unsigned first = face * 16;
    constexpr unsigned side = face * 32;
    constexpr auto a = TensorAccessorArgs<0>();
    auto pos = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    auto rec = TensorAccessor(a, get_arg_val<uint32_t>(1), 32);
    auto src = TensorAccessor(a, get_arg_val<uint32_t>(2), 256);
    auto raw = TensorAccessor(a, get_arg_val<uint32_t>(3), 6144);
    auto keys = TensorAccessor(a, get_arg_val<uint32_t>(4), 1088);
    auto c1 = TensorAccessor(a, get_arg_val<uint32_t>(5), 1088);
    auto r1 = TensorAccessor(a, get_arg_val<uint32_t>(6), 1088);
    auto c0 = TensorAccessor(a, get_arg_val<uint32_t>(7), 1088);
    auto r0 = TensorAccessor(a, get_arg_val<uint32_t>(8), 1088);
    unsigned stride = get_arg_val<uint32_t>(9), r = get_arg_val<uint32_t>(10), c = get_arg_val<uint32_t>(11);
    unsigned s = (c / 4) % 4, k = c % 4;
    cb_reserve_back(face, 1);
    auto p = get_write_ptr(face);
    noc_async_read(get_noc_addr(0, pos), p, 32);
    noc_async_read(get_noc_addr(0, rec), p + 32, 32);
    noc_async_read_barrier();
    auto w = (volatile tt_l1_ptr uint32_t *)p;
    unsigned end = w[s], h = w[8 + 2 * s], n = h >> 24, bp = end - n;
    if (bp < 4096 || end > 4208 || n > 8 || !n || bp / r == end / r)
        return;
    unsigned rb = p + 576, tb = rb + 6144;
    unsigned base = s * stride + stride / 2 - 4096 / r;
    auto arr = (halfptr)rb;
    auto box = arr + 2560;
    auto ra = get_noc_addr(c, raw);
    // There are 5 x 16 rows and 4 min/max rows, each 64 bytes.
    // Split reads as well as writes so neither processor reads a range
    // potentially written by the other, regardless of completion order.
    for (unsigned i = side; i < 5376; i += 64)
        noc_async_read(ra + i, rb + i, 32);
    for (unsigned j = 0; j < n; j++) {
        unsigned slot = (h >> (3 * j)) & 7;
        noc_async_read(get_noc_addr(s * 8 + slot, src) + k * 64 + side, p + 64 + j * 64 + side, 32);
    }
    noc_async_read_barrier();
    for (unsigned j = 0; j < n; j++) {
        if (r == 2 && !((bp + j) & 1))
            continue;
        unsigned z = (bp + j) / r + base;
        unsigned col[3] = {z, z / 32, z / 1024};
        bool final = (bp + j + 1) / r == end / r;
        auto v = (halfptr)(p + 64 + j * 64);
        if (z % 16 == 0)
            for (unsigned t = first; t < 512; t += 32)
                for (unsigned i = 0; i < 16; ++i)
                    arr[t + i] = 0;
        for (unsigned d = first; d < first + 16; d++)
            arr[z % 16 * 32 + d] = v[d];
        for (unsigned level = 1; level < 3; level++) {
            auto lo = box + 64 * (level - 1), hi = lo + 32;
            auto mean = arr + 512 * (2 * level - 1), rad = mean + 512;
            unsigned align = level == 1 ? 32 : 1024;
            if (z % align == 0 && col[level] % 16 == 0)
                for (unsigned t = first; t < 1024; t += 32)
                    for (unsigned i = 0; i < 16; ++i)
                        mean[t + i] = 0;
            for (unsigned d = first; d < first + 16; d++) {
                unsigned x = v[d];
                if (z % align == 0 || ordered(x) < ordered(lo[d]))
                    lo[d] = x;
                if (z % align == 0 || ordered(x) > ordered(hi[d]))
                    hi[d] = x;
                unsigned el = (lo[d] >> 7) & 255, eh = (hi[d] >> 7) & 255, e = el > eh ? el : eh;
                int a1 = scaled(lo[d], e), b1 = scaled(hi[d], e);
                mean[col[level] % 16 * 32 + d] = bf(b1 + a1, e - 1);
                rad[col[level] % 16 * 32 + d] = bf(b1 - a1, e - 1);
            }
        }
        if (!final && z % 16 != 15)
            continue;
        unsigned kt = z / 32 * 4 + k, bt = z / 1024 * 4 + k, st = z / 32768 * 4 + k;
        uint64_t adr[5] = {get_noc_addr(kt, keys), get_noc_addr(bt, c1),
                           get_noc_addr(bt, r1), get_noc_addr(st, c0), get_noc_addr(st, r0)};
        // Preserve the neighboring 16 exponents in this face's 32-byte
        // header. flush regenerates the entire selected 256-byte quadrant.
        for (unsigned u = 0; u < 5; u++)
            noc_async_read(adr[u] + side, tb + 1088 * u + side, 32);
        noc_async_read_barrier();
        for (unsigned u = 0; u < 5; u++) {
            unsigned id = col[(u + 1) / 2] % 32;
            auto tile = tb + 1088 * u;
            flush(arr + 512 * u, id, (byteptr)tile);
            unsigned data = 64 + 512 * face + 256 * (id / 16);
            noc_async_write(tile + side, adr[u] + side, 32);
            noc_async_write(tile + data, adr[u] + data, 256);
        }
        noc_async_write_barrier();
    }
    // 5 x 1024 B live tiles and 2 x 128 B min/max boxes. No state in the padding.
    for (unsigned i = side; i < 5376; i += 64)
        noc_async_write(rb + i, ra + i, 32);
    if constexpr (face == 0) {
        auto tail = (volatile tt_l1_ptr uint32_t *)(rb + 5376);
        for (unsigned t = 0; t < 768 / 4; t++)
            tail[t] = 0;
        noc_async_write(rb + 5376, ra + 5376, 768);
    }
    noc_async_write_barrier();
}
