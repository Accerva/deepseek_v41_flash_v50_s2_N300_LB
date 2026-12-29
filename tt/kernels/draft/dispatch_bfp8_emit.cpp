// SPDX-License-Identifier: Apache-2.0
// 20 tiles per chip. Keep all 64 exponent bytes and 20 live rows.
// 704-byte records occupy 13.75 KiB after the 1 KiB route header.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    const unsigned chip = get_arg_val<uint32_t>(2), j = get_arg_val<uint32_t>(3);
    cb_reserve_back(1, 1);
    const unsigned row = get_write_ptr(1);
    noc_async_read(get_noc_addr(chip * 20 + j, src), row, 2048);
    noc_async_read_barrier();
    cb_push_back(1, 1);
    cb_wait_front(16, 1);
    const unsigned p = get_read_ptr(16);
    auto send = [&](unsigned at, unsigned addr, unsigned n) {
        while (n) {
            const unsigned left = 1024 - at % 1024;
            const unsigned m = left < n ? left : n;
            noc_async_write(addr, get_noc_addr(1 + at / 1024, dst) + at % 1024, m);
            at += m;
            addr += m;
            n -= m;
        }
    };
    send(j * 704, p, 640);            // all exponents, faces 0/1 and rows 16..19 of face 2
    send(j * 704 + 640, p + 832, 64); // rows 16..19 of face 3
    if (j == 19) {
        cb_reserve_back(2, 1);
        unsigned z = get_write_ptr(2);
        for (unsigned i = 0; i < 1280; i += MEM_ZEROS_SIZE) {
            unsigned n = 1280 - i;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), z + i, n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        send(20 * 704, z, 1280); // finish the fourth 4096-byte page deterministically
    }
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
