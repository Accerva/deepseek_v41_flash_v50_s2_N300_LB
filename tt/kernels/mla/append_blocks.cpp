// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One writer per (sequence, 32 channels). A 32-row block is 16 native BFP4_B
// tiles. Only the affected tile of a touched page is read and written.
static inline unsigned mag(unsigned v, unsigned E) {
    unsigned e = (v >> 7) & 255u;
    if (!e || E > e + 3)
        return 0;
    unsigned m = 128u + (v & 127u), s = E - e + 5;
    return (m + ((1u << (s - 1)) - 1u) + ((m >> s) & 1)) >> s;
}
static inline unsigned nib(unsigned v, unsigned E) {
    unsigned q = mag(v, E);
    return q ? q | ((v >> 12) & 8) : 0;
}
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto pos = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    auto rec = TensorAccessor(a, get_arg_val<uint32_t>(1), 32);
    auto src = TensorAccessor(a, get_arg_val<uint32_t>(2), 1024);
    auto dst = TensorAccessor(a, get_arg_val<uint32_t>(3), 9216);
    unsigned cap = get_arg_val<uint32_t>(4), r = get_arg_val<uint32_t>(5);
    unsigned stride = get_arg_val<uint32_t>(6), c = get_arg_val<uint32_t>(7);
    unsigned s = c / 16, k = c % 16;
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, pos), p, 32);
    noc_async_read(get_noc_addr(0, rec), p + 32, 32);
    noc_async_read_barrier();
    auto w = (volatile tt_l1_ptr uint32_t *)p;
    unsigned end = w[s], n = w[8 + 2 * s] >> 24, bp = end - n;
    if (bp < 4096 || end > 4208 || n > 8 || !n)
        return;
    unsigned first = bp / r, last = end / r;
    if (first == last)
        return;
    unsigned base = s * stride + stride / 2 - 4096 / r;
    for (unsigned t = first; t < last; t++)
        noc_async_read(get_noc_addr(s * cap + t, src) + k * 64, p + 64 + (t - first) * 64, 64);
    auto buf = p + 576;
    for (unsigned page = first / 32; page <= (last - 1) / 32; page++) {
        unsigned phys = base / 32 + page;
        auto addr = get_noc_addr(phys, dst) + k * 576;
        noc_async_read(addr, buf, 576);
        noc_async_read_barrier();
        auto tile = (volatile tt_l1_ptr uint8_t *)buf;
        if (first <= page * 32)
            for (unsigned j = 0; j < 144; j++)
                ((volatile tt_l1_ptr uint32_t *)buf)[j] = 0;
        for (unsigned t = first; t < last; t++)
            if (t / 32 == page) {
                for (unsigned h = 0; h < 2; h++) {
                    auto row = (volatile tt_l1_ptr uint16_t *)(p + 64 + (t - first) * 64 + h * 32);
                    unsigned off = (t % 32 / 16) * 32 + h * 16 + t % 16;
                    unsigned mx = 0;
                    for (unsigned j = 0; j < 16; j++) {
                        unsigned v = row[j] & 32767;
                        if (v > mx)
                            mx = v;
                    }
                    unsigned E = (mx >> 7) + ((mx & 127) >= 112);
                    tile[off] = E;
                    for (unsigned j = 0; j < 8; j++)
                        tile[64 + 8 * off + j] = nib(row[2 * j], E) | (nib(row[2 * j + 1], E) << 4);
                }
            }
        noc_async_write(buf, addr, 576);
        noc_async_write_barrier();
    }
}
