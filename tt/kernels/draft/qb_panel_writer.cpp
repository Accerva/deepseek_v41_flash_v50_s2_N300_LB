// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Eight adjacent K tiles per producer, delivered once to the complete grid.
// Pool offsets are disjoint across senders and remain valid until this
// projection retires. Each block has its own ready flag on each consumer.
static inline void cast_qr6() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t block = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_arg_val<uint32_t>(2) + block * (8 * 2048);
    const uint32_t sem = get_arg_val<uint32_t>(3);
    cb_reserve_back(5, 8);
    auto src = get_write_ptr(5);
    for (uint32_t j = 0; j < 8; j++)
        noc_async_read(get_noc_addr(block * 8 + j, x), src + 2048 * j, rows * 64);
    const uint32_t x0 = get_arg_val<uint32_t>(4) & 255, y0 = get_arg_val<uint32_t>(4) >> 8;
    const uint32_t x1 = get_arg_val<uint32_t>(35) & 255, y1 = get_arg_val<uint32_t>(35) >> 8;
    noc_async_read_barrier();
    for (uint32_t j = 0; j < 8; j += (rows == 32 ? 4 : 1)) {
        const auto addr = dst + j * 2048;
        const auto target = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                           : get_noc_multicast_addr(x1, y1, x0, y0, addr);
        noc_async_write_multicast(src + j * 2048, target, rows == 32 ? 8192 : 1024, 32);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < 32; j++) {
        uint32_t xy = get_arg_val<uint32_t>(4 + j);
        noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, sem), 1);
    }
    noc_async_atomic_barrier();
}

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    unsigned lane = get_arg_val<uint32_t>(1);
    if (lane < 5)
        cast_qr6();
    auto panel = TensorAccessor(b, get_arg_val<uint32_t>(36), 2048);
    auto qout = TensorAccessor(b, get_arg_val<uint32_t>(37), 2048);
    for (unsigned j = 0; j < 2; j++) {
        cb_wait_front(2, 1);
        auto p = get_read_ptr(2);
        const unsigned q = 2 * lane + j;
        const unsigned block = (q / 5 * 5 + 4) * 16;
        // Only five rows are live per sequence in the last tile. The
        // remaining 27 are cleared once and never have a writer.
        if (q < 20) {
            for (unsigned t = 0; t < 14; ++t) {
                const auto dst = get_noc_addr(block + t, panel) + q % 5 * 32;
                noc_async_write(p + 32 + 64 * t, dst, 32);
                noc_async_write(p + 64 + 64 * t, dst + 512, 32);
            }
        }
        cb_wait_front(16, 2);
        if (q < 20) {
            for (unsigned t = 0; t < 2; ++t) {
                const auto src = get_read_ptr(16) + 2048 * t;
                const auto dst = get_noc_addr(block + 14 + t, panel) + q % 5 * 32;
                noc_async_write(src, dst, 32);
                noc_async_write(src + 512, dst + 512, 32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(2, 1);
        cb_pop_front(16, 2);
    }
    for (unsigned j = 0; j < 2; j++) {
        cb_wait_front(16, 2);
        for (unsigned t = 0; t < 2; t++) {
            auto src = get_read_ptr(16) + 2048 * t;
            unsigned q = 2 * lane + j;
            if (q >= 20)
                continue;
            unsigned tile = (q / 5 * 2 + (q % 5) / 4) * 16 + 14 + t;
            unsigned offset = (q % 5 / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            auto dst = get_noc_addr(tile, qout) + offset;
            noc_async_write(src, dst, 256);
            noc_async_write(src + 512, dst + 512, 256);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 2);
    }
}
