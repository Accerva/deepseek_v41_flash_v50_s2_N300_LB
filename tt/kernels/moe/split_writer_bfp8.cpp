// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
void kernel_main() {
    constexpr bool even = get_compile_time_arg_val(0);
    constexpr bool reg = get_compile_time_arg_val(1);
    constexpr unsigned burst = get_compile_time_arg_val(2);
    static_assert(burst == 8);
    constexpr auto a = TensorAccessorArgs<3>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto act = TensorAccessor(a, get_arg_val<uint32_t>(1), 2048);
    unsigned ring = get_arg_val<uint32_t>(3), su = get_arg_val<uint32_t>(4), sa = get_arg_val<uint32_t>(5);
    unsigned xy = get_arg_val<uint32_t>(6), px = xy & 255, py = xy >> 8;
    cb_wait_front(6, 1);
    auto plan = (volatile tt_l1_ptr uint32_t *)(get_read_ptr(6) + 4096);
    auto rows = (volatile tt_l1_ptr uint8_t *)(get_read_ptr(6) + 1280);
    unsigned count = plan[0] & 65535;
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, count);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, count);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, count);
    auto ready = (volatile tt_l1_ptr uint32_t *)su;
    auto ack = (volatile tt_l1_ptr uint32_t *)sa;
    if constexpr (reg && even)
        cb_reserve_back(7, 1);
    unsigned sx = get_arg_val<uint32_t>(7), sy = get_arg_val<uint32_t>(8);
    auto filled = (volatile tt_l1_ptr uint32_t *)sx;
    auto done = (volatile tt_l1_ptr uint32_t *)sy;
    unsigned stamp = 0;
    for (unsigned i = 0; i < count; i++) {
        unsigned v = plan[1 + 2 * i], dest = plan[2 + 2 * i], n = (v >> 9) & 255;
        // Gather only live rows. Unused rows are never scattered back.
        // Tiled L1 source [lane][K][face row], two 16-value faces per row.
        // CSR is stable in physical row order. Coalesce consecutive rows
        // inside both source and destination faces, especially for hot slots.
        unsigned pos[32], nr = 0;
        for (unsigned j = 0; j < n;) {
            unsigned t = rows[(v >> 17) + j];
            unsigned run = 1;
            while (j + run < n && ((j + run) & 15) && ((t + run) & 15) && rows[(v >> 17) + j + run] == t + run)
                ++run;
            pos[nr++] = t | (j << 8) | (run << 16);
            j += run;
        }
        for (unsigned block = 0; block < 160; block += 2 * burst) {
            // Pair partners consume exactly the same CSR. Each fetches half
            // of a contiguous K block, then the two exchange their L1 runs.
            unsigned k = block + (even ? 0 : burst);
            cb_reserve_back(0, 2 * burst);
            unsigned buf = get_write_ptr(0) + (even ? 0 : burst * 2048);
            // Resolve one lane's physical addresses once per burst. CSR rows
            // are increasing, so the next row in this lane reuses the table.
            uint64_t base5[burst];
            unsigned lane5 = 4;
            for (unsigned g = 0; g < nr; g++) {
                unsigned u = pos[g], r = u & 127, j = (u >> 8) & 31;
                if (lane5 != r / 32) {
                    lane5 = r / 32;
                    for (unsigned t = 0; t < burst; t++)
                        base5[t] = get_noc_addr(lane5 * 160 + k + t, x);
                }
                unsigned ptr = buf + j / 16 * 1024 + j % 16 * 32;
                unsigned off = (r / 16) % 2 * 1024 + r % 16 * 32, bytes = (u >> 16) * 32;
#pragma GCC unroll 4
                for (unsigned t = 0; t < burst; t++) {
                    auto src = base5[t] + off;
                    noc_async_read_one_packet(src, ptr + t * 2048, bytes);
                    noc_async_read_one_packet(src + 512, ptr + t * 2048 + 512, bytes);
                }
            }
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, sx), 1);
            ++stamp;
            noc_semaphore_wait_min(filled, stamp);
            unsigned dst = get_write_ptr(0) + (even ? burst * 2048 : 0);
            noc_async_read(get_noc_addr(px, py, dst), dst, burst * 2048);
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, sy), 1);
            noc_semaphore_wait_min(done, stamp);
            cb_push_back(0, 2 * burst);
        }
        unsigned slot = ring + (i & 1) * 6144;
        if constexpr (!even) {
            if (i >= 2)
                noc_semaphore_wait_min(ack, i - 1);
            cb_wait_front(16, 3);
            noc_async_write(get_read_ptr(16), get_noc_addr(px, py, slot), 6144);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px, py, su), 1);
            cb_pop_front(16, 3);
        } else {
            noc_semaphore_wait_min(ready, i + 1);
            cb_reserve_back(5, 3);
            noc_async_read(get_noc_addr(slot), get_write_ptr(5), 6144);
            noc_async_read_barrier();
            cb_push_back(5, 3);
            noc_semaphore_inc(get_noc_addr(px, py, sa), 1);
            cb_wait_front(16, 3);
            static_assert(reg);
            // Gate/Up in BF16. Only the SiLU result is packed. Each active
            // lane owns 3 tiles with 64 B of exponents preceding the data.
            constexpr unsigned size = 1088, width = 3 * size;
            unsigned tmp = get_write_ptr(7);
            if (dest & (1u << 16)) {
                for (unsigned l = 0; l < 4; l++)
                    if ((dest >> (28 + l)) & 1) {
                        for (unsigned u = 0; u < width; u += MEM_ZEROS_SIZE) {
                            unsigned bytes = MEM_ZEROS_SIZE < width - u ? MEM_ZEROS_SIZE : width - u;
                            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tmp + l * width + u, bytes);
                        }
                    }
                noc_async_read_barrier();
            }
            for (unsigned j = 0; j < n; j++) {
                unsigned r = rows[(v >> 17) + j];
                unsigned from = (j / 16) * 32 + j % 16;
                unsigned to = ((r / 16) % 2) * 32 + r % 16;
#pragma GCC unroll 3
                for (unsigned k = 0; k < 3; k++) {
                    unsigned src = get_read_ptr(16) + k * size;
                    unsigned dst = tmp + (r / 32) * width + k * size;
                    auto ex = (volatile tt_l1_ptr uint8_t *)src;
                    auto out = (volatile tt_l1_ptr uint8_t *)dst;
                    out[to] = ex[from];
                    out[to + 16] = ex[from + 16];
                    noc_async_read(get_noc_addr(src + 64 + 16 * from), dst + 64 + 16 * to, 16);
                    noc_async_read(get_noc_addr(src + 320 + 16 * from), dst + 320 + 16 * to, 16);
                }
            }
            noc_async_read_barrier();
            if (dest & (1u << 17)) {
                unsigned d = (dest & 65535) * 3;
                for (unsigned l = 0; l < 4; l++)
                    if ((dest >> (28 + l)) & 1)
                        for (unsigned k = 0; k < 3; k++)
                            noc_async_write(tmp + l * width + k * size, get_noc_addr(d++, act), size);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 3);
        }
    }
    noc_semaphore_set(filled, 0);
    noc_semaphore_set(done, 0);
    if constexpr (even) {
        noc_async_atomic_barrier();
        noc_semaphore_set(ready, 0);
    } else {
        if (count)
            noc_semaphore_wait_min(ack, count);
        noc_async_atomic_barrier();
        noc_semaphore_set(ack, 0);
    }
}
