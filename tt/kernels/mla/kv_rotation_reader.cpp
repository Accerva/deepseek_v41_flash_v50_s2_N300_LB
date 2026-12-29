// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// One logical token per worker. H=1 writes compressed K/V or ordinary K/V
// directly into the destination row. H=32 writes the tiled index queries.
void kernel_main() {
    constexpr uint32_t D = get_compile_time_arg_val(0), H = get_compile_time_arg_val(1);
    constexpr uint32_t ratio = get_compile_time_arg_val(2), cap = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const auto y = TensorAccessor(a, get_arg_val<uint32_t>(2), H == 32 ? 2048 : 2 * D);
    const auto pos = TensorAccessor(a, get_arg_val<uint32_t>(3), 32);
    const uint32_t q = get_arg_val<uint32_t>(4);
    const uint32_t row = (q % 32) / 16 * 1024 + (q % 16) * 32;
    cb_reserve_back(2, 1);
    const auto p = get_write_ptr(2);
    noc_async_read(get_noc_addr(0, pos), p, 32);
    cb_reserve_back(0, 2);
    cb_reserve_back(1, 4);
    for (uint32_t v = 0; v < 4; v++)
        noc_async_read(get_noc_addr(q * 4 + v, w), get_write_ptr(1) + 2048 * v, 2048);
    for (uint32_t h = 0; h < H; h++) {
        const auto off = (q / 32 * H + h) * (D / 32);
        for (uint32_t j = 0; j < 2; j++) {
            auto dst = get_write_ptr(0) + 2048 * j + (h / 16) * 1024 + h % 16 * 32;
            auto src = get_noc_addr(off + D / 32 - 2 + j, x) + row;
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512, dst + 512, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1, 4);
    cb_push_back(0, 2);
    uint32_t t = ((volatile tt_l1_ptr uint32_t *)p)[q % 8] + q / 8;
    uint32_t slot = ratio == 3 ? q / 8 : ratio == 0 ? t % cap : t / (ratio ? ratio : 1);
    bool write = ratio != 2 || (t & 1);
    ((volatile tt_l1_ptr uint32_t *)p)[0] = write ? slot : 0xffffffff;
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t j = 0; j < D / 32 - 2; j++) {
            auto src = get_noc_addr((q / 32 * H + h) * (D / 32) + j, x) + row;
            auto dst = p + 32 + (H == 1 ? 64 * j : j * 2048 + (h / 16) * 1024 + (h % 16) * 32);
            noc_async_read(src, dst, 32);
            noc_async_read(src + 512, dst + (H == 1 ? 32 : 512), 32);
        }
    }
    noc_async_read_barrier();
    if constexpr (H == 32) {
        noc_async_write(p + 32, get_noc_addr(q * 4, y), 2048);
        noc_async_write(p + 2080, get_noc_addr(q * 4 + 1, y), 2048);
    } else if (write) {
        noc_async_write(p + 32, get_noc_addr(q % 8 * cap + slot, y), 2 * D - 128);
    }
    noc_async_write_barrier();
    cb_push_back(2, 1);
}
