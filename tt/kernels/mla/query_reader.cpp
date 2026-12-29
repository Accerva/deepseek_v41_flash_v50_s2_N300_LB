// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Forward maps eight heads from one row of [1,n,4096] into a [n,8,512]
// panel. Inverse maps the eight live rows of that panel back. The two
// rotary tiles feed the compute engine while the other 14 are in flight.
void kernel_main() {
    constexpr bool inv = get_compile_time_arg_val(0);
    constexpr auto a = TensorAccessorArgs<1>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    uint32_t q = get_arg_val<uint32_t>(3);
    const uint32_t row = (q % 32) / 16 * 1024 + (q % 16) * 32;
    const uint32_t base = q / 32 * 128;
    cb_reserve_back(0, 2);
    cb_reserve_back(1, 4);
    for (uint32_t v = 0; v < 4; ++v)
        noc_async_read(get_noc_addr(q * 4 + v, w), get_write_ptr(1) + 2048 * v, 2048);
    for (uint32_t j = 14; j < 16; ++j) {
        auto dst = get_write_ptr(0) + 2048 * (j - 14);
        if constexpr (inv) {
            const auto addr =
                get_noc_addr((q / 5 * 2 + (q % 5) / 4) * 16 + j, x) + ((q % 5) / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            noc_async_read(addr, dst, 256);
            noc_async_read(addr + 512, dst + 512, 256);
        } else {
            for (uint32_t h = 0; h < 8; ++h) {
                auto src = get_noc_addr(base + h * 16 + j, x) + row;
                noc_async_read(src, dst + 32 * h, 32);
                noc_async_read(src + 512, dst + 512 + 32 * h, 32);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, 2);
    cb_push_back(1, 4);
    cb_reserve_back(2, 1);
    const auto p = get_write_ptr(2);
    for (uint32_t j = 0; j < 14; ++j) {
        if constexpr (inv) {
            const auto addr =
                get_noc_addr((q / 5 * 2 + (q % 5) / 4) * 16 + j, x) + ((q % 5) / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            noc_async_read(addr, p + 512 * j, 256);
            noc_async_read(addr + 512, p + 512 * j + 256, 256);
        } else {
            for (uint32_t h = 0; h < 8; ++h) {
                auto src = get_noc_addr(base + h * 16 + j, x) + row;
                noc_async_read(src, p + 512 * j + 32 * h, 32);
                noc_async_read(src + 512, p + 512 * j + 256 + 32 * h, 32);
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t j = 0; j < 14; ++j) {
        if constexpr (inv) {
            for (uint32_t h = 0; h < 8; ++h) {
                auto dst = get_noc_addr(base + h * 16 + j, y) + row;
                noc_async_write(p + 512 * j + 32 * h, dst, 32);
                noc_async_write(p + 512 * j + 256 + 32 * h, dst + 512, 32);
            }
        } else {
            const auto dst =
                get_noc_addr((q / 5 * 2 + (q % 5) / 4) * 16 + j, y) + ((q % 5) / 2 % 2) * 1024 + (q % 5 % 2) * 256;
            noc_async_write(p + 512 * j, dst, 256);
            noc_async_write(p + 512 * j + 256, dst + 512, 256);
        }
    }
    noc_async_write_barrier();
}
