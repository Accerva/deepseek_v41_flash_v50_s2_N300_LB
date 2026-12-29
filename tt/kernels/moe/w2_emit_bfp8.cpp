// SPDX-License-Identifier: Apache-2.0
// Stream groups of four W2 output tiles immediately to a sender or two local receivers.
// The weight reader rotates packet order by core, so wave t has logical lane (t+core)%C.
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr unsigned B = get_compile_time_arg_val(1);
    constexpr auto a = TensorAccessorArgs<2>();
    constexpr auto b = TensorAccessorArgs<decltype(a)::next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 2048);
    const auto jobs = TensorAccessor(b, get_arg_val<uint32_t>(1), 1024);
    const auto seed = TensorAccessor(b, get_arg_val<uint32_t>(3), 2048);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t addr = get_arg_val<uint32_t>(5);
    const uint32_t lo = get_arg_val<uint32_t>(6), hi = get_arg_val<uint32_t>(7);
    const uint32_t stride = get_arg_val<uint32_t>(8);
    cb_reserve_back(3, 1);
    auto p = get_write_ptr(3);
    for (unsigned j = 0; j < 2; j++)
        noc_async_read(get_noc_addr(j, jobs), p + 1024 * j, 1024);
    auto job_words = (volatile tt_l1_ptr uint32_t *)p;
    noc_async_read_barrier();
    unsigned word = 0;
    for (unsigned t = 0; t < 4; t++)
        word |= job_words[3 + ((t + core) % 4)] << (8 * t);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, word);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, word);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, word);
    auto prefetch_seed = [&](unsigned lane) {
        cb_reserve_back(4, 4);
        for (uint32_t j = 0; j < 4; j++)
            noc_async_read(get_noc_addr(lane * 160 + core * 4 + j, seed), get_write_ptr(4) + j * 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(4, 4);
    };
    prefetch_seed(core % C);
    for (uint32_t t = 0; t < C; t++) {
        const uint32_t lane = (t + core) % C;
        const uint32_t n = job_words[0];
        uint32_t at = 0;
        for (uint32_t i = 0; i < n; ++i) {
            unsigned mask = job_words[8 + i] >> 28, z = mask & ((1u << lane) - 1);
            // SWAR popcount of a four-bit lane mask.
            unsigned r = (z & 5) + ((z >> 1) & 5);
            unsigned idx = at + (r & 3) + (r >> 2);
            r = (mask & 5) + ((mask >> 1) & 5);
            at += (r & 3) + (r >> 2);
            if (!(mask & (1u << lane)))
                continue;
            cb_reserve_back(0, 3);
            for (uint32_t j = 0; j < 3; j++)
                noc_async_read(get_noc_addr(idx * 3 + j, x), get_write_ptr(0) + j * 1088, 1088);
            noc_async_read_barrier();
            cb_push_back(0, 3);
        }
        if (t + 1 < C)
            prefetch_seed((lane + 1) % C);
        cb_wait_front(16, 4);
        const uint32_t sem = get_arg_val<uint32_t>(9 + t);
        unsigned next = get_arg_val<uint32_t>(13), part = core % 5;
        unsigned to = hi ? addr + stride * t : addr + stride * (t & 1);
        for (unsigned j = 0; j < 2; j++) {
            unsigned xy = hi ? (j ? hi : lo) : (t < 2 ? lo : next);
            noc_async_write(get_read_ptr(16) + j * 2 * B, get_noc_addr(xy & 255, xy >> 8, to + (hi ? 0 : j * 2 * B)),
                            2 * B);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(lo & 255, lo >> 8, sem), hi ? 1u : (3u << (2 * part)));
        if (hi)
            noc_semaphore_inc(get_noc_addr(hi & 255, hi >> 8, sem), 1);
        cb_pop_front(16, 4);
    }
    noc_async_atomic_barrier();
}
