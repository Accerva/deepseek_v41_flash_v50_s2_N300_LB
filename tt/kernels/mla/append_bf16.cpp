// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One logical sequence on each of two chips. Commit only the path actually
// consumed by the target. Each of four channel workers owns an entire tile.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto pos = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    const auto rec = TensorAccessor(a, get_arg_val<uint32_t>(1), 32);
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(2), 256);
    const auto keys = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
    const auto chip = TensorAccessor(a, get_arg_val<uint32_t>(4), 32);
    const uint32_t ratio = get_arg_val<uint32_t>(5), ch = get_arg_val<uint32_t>(6);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, pos), p, 32);
    noc_async_read(get_noc_addr(0, rec), p + 32, 32);
    noc_async_read(get_noc_addr(0, chip), p + 64, 32);
    noc_async_read_barrier();
    auto w = (volatile tt_l1_ptr uint32_t *)p;
    const unsigned s = w[16] & 3u, end = w[s], hdr = w[8 + 2 * s], n = hdr >> 24;
    if (!n || n > 8 || end > 4208 || end < 4096 + n)
        return;
    const unsigned bp = end - n, lo = bp / ratio, hi = end / ratio;
    if (hi == lo)
        return;
    const auto v = p + 96;
    for (unsigned t = lo; t < hi; t++) {
        const unsigned j = (t + 1) * ratio - 1 - bp;
        const unsigned slot = (hdr >> (3 * j)) & 7u;
        noc_async_read(get_noc_addr(8 * s + slot, src) + ch * 64, v + 64 * (t - lo), 64);
    }
    const auto tile = v + 512;
    for (unsigned page = lo / 32; page <= (hi - 1) / 32; page++) {
        const auto addr = get_noc_addr(4 * page + ch, keys);
        noc_async_read(addr, tile, 2048);
        noc_async_read_barrier();
        auto out = (volatile tt_l1_ptr uint16_t *)tile;
        auto raw = (volatile tt_l1_ptr uint16_t *)v;
        for (unsigned t = lo; t < hi; t++)
            if (t / 32 == page) {
                const auto c = t % 32;
                for (unsigned k = 0; k < 32; k++) {
                    out[(k / 16) * 512 + (c / 16) * 256 + 16 * (k % 16) + c % 16] = raw[32 * (t - lo) + k];
                }
            }
        noc_async_write(tile, addr, 2048);
        noc_async_write_barrier();
    }
}
