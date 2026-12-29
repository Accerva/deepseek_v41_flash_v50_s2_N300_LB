// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    auto q = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    auto kv = TensorAccessor(b, get_arg_val<uint32_t>(1), 2048);
    auto ones = TensorAccessor(c, get_arg_val<uint32_t>(2), 1088);
    unsigned id = get_arg_val<uint32_t>(3), seq = id / 5, slot = id % 5;
    unsigned start = (seq * 2 + slot / 4) * 16, offset = slot / 2 % 2 * 1024 + slot % 2 * 256;
    cb_reserve_back(0, 16);
    cb_reserve_back(6, 1);
    noc_async_read(get_noc_addr(0, ones), get_write_ptr(6), 1088);
    unsigned p = get_write_ptr(0);
    for (unsigned j = 0; j < 16; j++) {
        unsigned k = (j + id) & 15;
        auto src = get_noc_addr(start + k, q) + offset;
        noc_async_read(src, p + k * 2048, 256);
        noc_async_read(src + 512, p + k * 2048 + 512, 256);
    }
    noc_async_read_barrier();
    cb_push_back(0, 16);
    cb_push_back(6, 1);
    for (unsigned j = 0; j < 5; j++) {
        cb_reserve_back(1, 16);
        auto dst = get_write_ptr(1);
        for (unsigned t = 0; t < 16; t++) {
            auto k = (t + id) & 15;
            noc_async_read(get_noc_addr(seq * 80 + j * 16 + k, kv), dst + 2048 * k, 2048);
        }
        noc_async_read_barrier();
        cb_push_back(1, 16);
    }
}
