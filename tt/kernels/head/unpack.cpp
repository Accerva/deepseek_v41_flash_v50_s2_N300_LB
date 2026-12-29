// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Local controls and sharded rows from one H2D. The TP8 gather has completed.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto ctl = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096);
    const auto tables = TensorAccessor(a, get_arg_val<uint32_t>(1), 4096);
    const auto ids = TensorAccessor(a, get_arg_val<uint32_t>(2), 128);
    const auto meta = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    const auto order = TensorAccessor(a, get_arg_val<uint32_t>(4), 256);
    const auto emb = TensorAccessor(a, get_arg_val<uint32_t>(5), 1280);
    const auto req = TensorAccessor(a, get_arg_val<uint32_t>(6), 64);
    const auto ready1 = TensorAccessor(a, get_arg_val<uint32_t>(7), 64);
    const auto ready14 = TensorAccessor(a, get_arg_val<uint32_t>(8), 64);
    const auto row = get_arg_val<uint32_t>(11);
    const auto eng = TensorAccessor(a, get_arg_val<uint32_t>(row < 32 ? 9 : 10), 12288);
    cb_reserve_back(0, 1);
    auto p = get_write_ptr(0);
    for (unsigned j = 0; j < 3; j++)
        noc_async_read(get_noc_addr((row / 8) * 36 + 11 + (row % 8) * 3 + j, tables), p + 4096 * j, 4096);
    if (row < 32) {
        const unsigned start = row * 1280, off = start % 4096;
        unsigned n = 4096 - off;
        if (n > 1280)
            n = 1280;
        noc_async_read(get_noc_addr(start / 4096, ctl) + off, p + 12288, n);
        if (n < 1280)
            noc_async_read(get_noc_addr(start / 4096 + 1, ctl), p + 12288 + n, 1280 - n);
    }
    if (row == 32)
        noc_async_read(get_noc_addr(10, ctl), p + 12288, 1536);
    noc_async_read_barrier();
    noc_async_write(p, get_noc_addr(row % 32, eng), 12288);
    if (row < 32)
        noc_async_write(p + 12288, get_noc_addr(row, emb), 1280);
    if (row == 32) {
        auto x = p + 12288;
        noc_async_write(x, get_noc_addr(0, ids), 128);
        for (unsigned j = 0; j < 32; j++)
            noc_async_write(x + 128 + j * 32, get_noc_addr(j, meta), 32);
        noc_async_write(x + 1152, get_noc_addr(0, order), 256);
        noc_async_write(x + 1408, get_noc_addr(0, req), 64);
        noc_async_write(x + 1472, get_noc_addr(0, ready1), 64);
        noc_async_write(x + 1472, get_noc_addr(0, ready14), 64);
    }
    noc_async_write_barrier();
}
