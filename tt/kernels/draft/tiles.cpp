// SPDX-License-Identifier: Apache-2.0
// Direct read of the TP-local tiled tensor. The other three ranks were
// gathered as 8 chips x 3 ranks x 25 KiB of row-major data.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<decltype(a)::next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0), 1024);
    const auto x = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    const auto own = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    const unsigned local = get_arg_val<uint32_t>(3), core = get_arg_val<uint32_t>(4);
    cb_reserve_back(1, 1);
    const unsigned p = get_write_ptr(1);
    for (unsigned t = core; t < 480; t += 64) {
        unsigned lane = t / 160, k = t % 160, n = lane < 2 ? 8 : 4;
        if (lane == 2) {
            for (unsigned r = 0; r < 4; ++r) {
                unsigned off = p + (r / 2) * 1024 + (r % 2) * 256 + 128;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), off, 128);
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), off + 512, 128);
            }
        }
        for (unsigned r = 0; r < 4; ++r) {
            unsigned dst = p + (r / 2) * 1024 + (r % 2) * 256;
            if (r == local) {
                auto addr = get_noc_addr(k, own) + (lane / 2) * 1024 + (lane % 2) * 256;
                noc_async_read(addr, dst, n * 32);
                noc_async_read(addr + 512, dst + 512, n * 32);
            } else {
                unsigned host = r - (r > local);
                unsigned page = lane < 2 ? lane * 10 + k / 16 : 20 + (k % 80) / 16;
                for (unsigned j = 0; j < n; ++j) {
                    unsigned chip = lane < 2 ? j : 2 * j + k / 80;
                    auto addr = get_noc_addr(chip * 75 + host * 25 + page, src) + (k % 16) * 64;
                    noc_async_read(addr, dst + j * 32, 32);
                    noc_async_read(addr + 32, dst + 512 + j * 32, 32);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(p, get_noc_addr(t, x), 2048);
        noc_async_write_barrier();
    }
    // No dispatch can reference lane 3. Keep the dead tile range at zero
    // because this scratch is shared with the full 32-row target.
    for (unsigned t = 480 + core; t < 640; t += 64) {
        for (unsigned off = 0; off < 2048; off += MEM_ZEROS_SIZE) {
            constexpr unsigned z = MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + off, z < 2048 - off ? z : 2048 - off);
        }
        noc_async_read_barrier();
        noc_async_write(p, get_noc_addr(t, x), 2048);
        noc_async_write_barrier();
    }
}
