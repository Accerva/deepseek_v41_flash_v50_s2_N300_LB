// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Each worker owns a contiguous page range from one source chip. Workers
// 3..34 use only [0,72) KiB in ep, leaving the decoded Combine output at
// +88 KiB intact. The local source is read directly from its DRAM pages.
void kernel_main() {
    constexpr unsigned pages = get_compile_time_arg_val(0);
    constexpr unsigned stride = get_compile_time_arg_val(2);
    constexpr unsigned output_stride = get_compile_time_arg_val(4);
    static_assert(output_stride == stride || output_stride == 8 * stride);
    constexpr auto a = TensorAccessorArgs<1>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    auto arg = [](unsigned i) { return get_arg_val<uint32_t>(i); };
    const auto src = TensorAccessor(a, arg(0), stride);
    const auto dst = TensorAccessor(b, arg(1), output_stride);
    const unsigned slot = arg(2), owner = arg(4), first = arg(5), count = arg(6);
    auto *flag = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(arg(3));
    if (arg(7)) {
        for (unsigned i = 0; i < count; ++i)
            noc_async_read(get_noc_addr(first + i, src), slot + i * stride, stride);
        noc_async_read_barrier();
    } else {
        noc_semaphore_wait(flag, 1);
        noc_semaphore_set(flag, 0);
    }
    // With one tile row a width gather concatenates complete tile strips.
    // The row-major taps instead concatenate a chip slice within each row.
    constexpr bool row_slice = output_stride != stride;
    const unsigned start = first + (row_slice ? 0 : owner * pages);
    const unsigned offset = row_slice ? owner * stride : 0;
    for (unsigned i = 0; i < count; ++i)
        noc_async_write(slot + i * stride, get_noc_addr(start + i, dst) + offset, stride);
    noc_async_write_barrier();
}
