// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
// One local query per core. All 32 index heads, prefix in blocks of 32.
void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    auto q = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    auto keys = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    auto w = TensorAccessor(a, get_arg_val<uint32_t>(2), 64);
    auto own = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    uint32_t core = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, 5);
    auto p = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, own), p, 32);
    noc_async_read_barrier();
    const uint32_t query = (core / groups) * 8 + *(volatile tt_l1_ptr uint32_t *)p;
    for (uint32_t k = 0; k < 4; k++)
        noc_async_read(get_noc_addr(query * 4 + k, q), p + 2048 * k, 2048);
    noc_async_read(get_noc_addr(query, w), p + 8192, 64);
    noc_async_read_barrier();
    auto v = (volatile tt_l1_ptr uint32_t *)(p + 8192);
    for (int col = 0; col < 8; col++) {
        uint32_t x = v[col], y = v[col + 8];
        for (int j = 0; j < 32; j++) {
            v[256 * (j / 16) + 8 * (j % 16) + 128 + col] = y;
            v[256 * (j / 16) + 8 * (j % 16) + col] = x;
        }
    }
    cb_push_back(0, 5);
    for (uint32_t i = 0; i < blocks; i += 2) {
        cb_reserve_back(1, 8);
        auto dst = get_write_ptr(1);
        for (uint32_t k = 0; k < 8; k++)
            noc_async_read(get_noc_addr(4 * ((core % groups) * blocks + i) + k, keys), dst + 2048 * k, 2048);
        noc_async_read_barrier();
        cb_push_back(1, 8);
    }
}
