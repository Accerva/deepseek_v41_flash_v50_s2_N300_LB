// SPDX-License-Identifier: Apache-2.0
// Restore three remote tiles using the unpacker. Local values stay BF16.
// One owner writes every lane of a given 32-column block, including dead rows.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<decltype(a)::next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 1024);
    const auto x = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    const auto own = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    const unsigned local = get_arg_val<uint32_t>(3), core = get_arg_val<uint32_t>(4);
    cb_reserve_back(2, 1);
    const unsigned tmp = get_write_ptr(2), zero = tmp + 2048;
    for (unsigned i = 0; i < 2048; i += MEM_ZEROS_SIZE) {
        unsigned n = 2048 - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero + i, n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    for (unsigned k = core; k < 192; k += 64) {
        cb_reserve_back(1, 3);
        if (k < 160) {
            const unsigned tile = k % 20;
            for (unsigned host = 0; host < 3; host++) {
                const unsigned base = k / 20 * 42 + host * 14;
                const unsigned p = get_write_ptr(1) + host * 1088;
                auto fetch = [&](unsigned at, unsigned addr, unsigned n) {
                    while (n) {
                        const unsigned left = 1024 - at % 1024;
                        const unsigned m = left < n ? left : n;
                        noc_async_read(get_noc_addr(base + at / 1024, src) + at % 1024, addr, m);
                        at += m;
                        addr += m;
                        n -= m;
                    }
                };
                fetch(tile * 704, p, 640);
                fetch(tile * 704 + 640, p + 832, 64);
                for (unsigned j = 0; j < 192; j += MEM_ZEROS_SIZE) {
                    unsigned n = 192 - j;
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + 640 + j, n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
                    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + 896 + j, n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
                }
            }
            noc_async_read(get_noc_addr(k, own), tmp, 2048);
            noc_async_read_barrier();
        }
        // The extra half-wave recycles three initialized records, without a write.
        cb_push_back(1, 3);
        cb_wait_front(16, 3);
        if (k < 160) {
            for (unsigned lane = 0; lane < 3; lane++) {
                auto addr = get_noc_addr(lane * 160 + k, x);
                const unsigned span = lane < 2 ? 256 : 128;
                for (unsigned r = 0; r < 4; r++) {
                    const unsigned host = r - (r > local);
                    const unsigned row = r == local ? tmp : get_read_ptr(16) + 2048 * host;
                    const unsigned p = row + (lane / 2) * 1024 + (lane % 2) * 256;
                    const unsigned offset = (r / 2) * 1024 + (r % 2) * 256;
                    noc_async_write(p, addr + offset, span);
                    noc_async_write(p + 512, addr + offset + 512, span);
                    if (lane == 2) {
                        noc_async_write(zero, addr + offset + 128, 128);
                        noc_async_write(zero, addr + offset + 640, 128);
                    }
                }
            }
            noc_async_write(zero, get_noc_addr(480 + k, x), 2048);
            noc_async_write_barrier();
        }
        cb_pop_front(16, 3);
    }
}
