// SPDX-License-Identifier: Apache-2.0
// Eliminates the 960 KB D2H -> CPU T.cat -> 960 KB H2D detour for tap_dev[37..39]!
// Host sends ONLY a tiny 128-byte `src_map[32]` (int32: accepted source row in tap_dev, or -1 if unused).
// Supports BOTH B32C4 (`offset * 8 + seq`) AND B16C8 tree paths (`accepted_tree_slot * 4 + seq`)!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a_map = TensorAccessorArgs<0>();
    constexpr auto a_t0 = TensorAccessorArgs<a_map.next_compile_time_args_offset()>();
    constexpr auto a_t1 = TensorAccessorArgs<a_t0.next_compile_time_args_offset()>();
    constexpr auto a_t2 = TensorAccessorArgs<a_t1.next_compile_time_args_offset()>();
    constexpr auto a_out = TensorAccessorArgs<a_t2.next_compile_time_args_offset()>();

    const uint32_t map_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0_addr = get_arg_val<uint32_t>(1);
    const uint32_t t1_addr = get_arg_val<uint32_t>(2);
    const uint32_t t2_addr = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);

    const auto map_acc = TensorAccessor(a_map, map_addr, 128);
    const auto t0_acc = TensorAccessor(a_t0, t0_addr, 1280);
    const auto t1_acc = TensorAccessor(a_t1, t1_addr, 1280);
    const auto t2_acc = TensorAccessor(a_t2, t2_addr, 1280);
    const auto out_acc = TensorAccessor(a_out, out_addr, 3840);

    cb_reserve_back(0, 1);
    const uint32_t buf = get_write_ptr(0);
    noc_async_read(get_noc_addr(0, map_acc), buf, 128);
    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    const int32_t src_row = reinterpret_cast<const volatile tt_l1_ptr int32_t *>(buf)[core];
    const uint32_t payload = buf + 128u;
    if (src_row >= 0 && src_row < 32) {
        const uint32_t sr = static_cast<uint32_t>(src_row);
        noc_async_read(get_noc_addr(sr, t0_acc), payload, 1280);
        noc_async_read(get_noc_addr(sr, t1_acc), payload + 1280u, 1280);
        noc_async_read(get_noc_addr(sr, t2_acc), payload + 2560u, 1280);
        noc_async_read_barrier();
    } else {
        auto *z = reinterpret_cast<uint32_t *>(payload);
        for (uint32_t i = 0; i < 960u; ++i)
            z[i] = 0;
        asm volatile("" ::: "memory");
    }

    noc_async_write(payload, get_noc_addr(core, out_acc), 3840);
    noc_async_write_barrier();
    cb_push_back(0, 1);
    cb_pop_front(0, 1);
}
