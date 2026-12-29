// SPDX-License-Identifier: Apache-2.0
// Pairs each odd-position tree node with its EXACT tree parent (`parent_q`) instead of `q - B`,
// enabling exact ratio-2 compressed KV for arbitrary non-chain B16C8 verification trees!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t B_UNUSED = get_compile_time_arg_val(0);
    constexpr uint32_t C_UNUSED = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    (void)B_UNUSED;
    (void)C_UNUSED;

    const auto tmeta = TensorAccessor(a, get_arg_val<uint32_t>(0), 32);
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    const auto prev = TensorAccessor(a, get_arg_val<uint32_t>(2), 2048);
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t core = get_arg_val<uint32_t>(4);

    cb_reserve_back(0, 1);
    const uint32_t p = get_write_ptr(0);
    for (uint32_t q = core; q < 32u; q += 64u) {
        noc_async_read(get_noc_addr(q, tmeta), p, 32);
        noc_async_read_barrier();
        const auto *m = reinterpret_cast<const volatile tt_l1_ptr uint32_t *>(p);
        const uint32_t depth = m[4];
        const uint32_t seq = m[5] & 0xFFFFu;
        const uint32_t parent_q = m[5] >> 16;
        const uint32_t node = m[6];
        const uint32_t base_pos = m[7];
        const uint32_t logical = base_pos + depth;
        const uint32_t slot = ((logical / 2u) % 4u) * 8u + seq;

        uint64_t addr;
        if (logical & 1u) {
            addr = (depth == 0u) ? get_noc_addr(slot, prev) : get_noc_addr(parent_q, src);
        } else {
            addr = get_noc_addr(q, src);
        }
        noc_async_read(addr, p + 32u, 2048);
        noc_async_read_barrier();
        noc_async_write(p + 32u, get_noc_addr(q, out), 2048);
        // Only trunk nodes update `prev` ring so root branches don't clobber trunk even-token state
        if (!(logical & 1u) && node == depth) {
            noc_async_write(p + 32u, get_noc_addr(slot, prev), 2048);
        }
        noc_async_write_barrier();
    }
}
