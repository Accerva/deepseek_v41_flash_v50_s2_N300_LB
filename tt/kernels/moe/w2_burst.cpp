// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
// Reserve two weight blocks. The next read is issued before the previous
// transaction is published. Only cross-lane cache reuse needs mirroring.
void kernel_main() {
    constexpr unsigned pool = get_compile_time_arg_val(0);
    constexpr unsigned spare = get_compile_time_arg_val(1);
    constexpr bool small = get_compile_time_arg_val(2);
    constexpr unsigned B = get_compile_time_arg_val(3);
    static_assert(B == 6);
    constexpr auto a = TensorAccessorArgs<4>();
    const auto w = TensorAccessor(a, get_arg_val<uint32_t>(0), 576);
    const auto jobs = TensorAccessor(a, get_arg_val<uint32_t>(1), 1024);
    unsigned core = get_arg_val<uint32_t>(2), xy = 0, tmp = 0;
    if constexpr (small) {
        xy = get_arg_val<uint32_t>(3);
        cb_reserve_back(7, 1);
        tmp = get_write_ptr(7);
    }
    cb_reserve_back(2, 1);
    unsigned p = get_write_ptr(2);
    for (unsigned j = 0; j < 2; j++)
        noc_async_read(get_noc_addr(j, jobs), p + j * 1024, 1024);
    auto h = (volatile tt_l1_ptr uint32_t *)p;
    auto cache = (volatile tt_l1_ptr uint32_t *)(p + 2048);
    auto available = (volatile tt_l1_ptr uint32_t *)(p + 3200);
    constexpr unsigned ext = 0x80000000u;
    unsigned remote = pool + 256 * 1024 + (core & 1) * 192 * 1024;
    auto ptr = [&](unsigned pos) {
        if constexpr (small)
            if (pos & ext)
                return get_noc_addr(xy & 255, xy >> 8, pos & ~ext);
        return get_noc_addr(pos);
    };
    noc_async_read_barrier();
    unsigned slots = h[0], used = 0, nfree = 0, pending = 0;
    const unsigned ring = get_write_ptr(1);
    unsigned future = 15, issued = 0;
    unsigned mirror = 0, release = 0;
    auto retire = [&](unsigned b) {
        noc_async_read_barrier_with_trid(1 + b);
        cb_push_back(1, 12);
        if (release)
            available[nfree++] = release;
        if (mirror) {
            noc_async_write(ring + b * 6912, ptr(mirror), 6912);
            ++pending;
        }
    };
    for (unsigned t = 0; t < 4; t++) {
        const unsigned bit = 1u << ((t + core) % 4);
        future ^= bit;
        bool held = false;
        for (unsigned j = 0; j < slots; j++) {
            unsigned entry = h[8 + j], lanes = entry >> 28;
            if (!t)
                cache[j] = 0;
            if (!(lanes & bit))
                continue;
            // Four groups fit in CB1. A mirrored source is not touched until
            // all outstanding copies have retired, even if the FPU ran ahead.
            cb_reserve_back(1, held ? 24 : 12);
            unsigned block = issued % 4, buf = ring + block * 6912, pos = cache[j];
            if (pending) {
                noc_async_write_barrier();
                pending = 0;
            }
            noc_async_read_set_trid(1 + block);
            if (pos) {
                noc_async_read(ptr(pos), buf, 6912);
            } else {
                // K-major order in the CB is unchanged. Only the physical
                // DRAM stride differs. Each 12-tile group touches 1–3 banks.
                unsigned row = ((entry & 511) * 40 + core) * (12 / B);
                static_assert(12 % B == 0);
                unsigned q = ((uint64_t)row * 0xAAAAAAABULL) >> 35;
                unsigned addr = row + 12 * (B - 1) * q;
#pragma GCC unroll 3
                for (unsigned j = 0; j < 12; j += B) {
                    noc_async_read(get_noc_addr(addr, w), buf + j * 576, B * 576);
                    ++addr;
                }
            }
            if (held)
                retire((issued - 1) % 4);
            ++issued;
            held = true;
            release = pos && !(lanes & future) ? pos : 0;
            mirror = 0;
            if (!pos && (lanes & future) && (nfree || used < (small ? 64 : 80))) {
                if (nfree)
                    pos = available[--nfree];
                else {
                    if constexpr (small) {
                        pos = (core >= 32 || used < 18) ? pool + 6912 * used
                              : used < 28               ? spare + 6912 * (used - 18)
                              : used < 36               ? tmp + 6912 * (used - 28)
                                                        : ext | (remote + 6912 * (used - 36));
                    } else {
                        pos = used < 56   ? pool + 6912 * used
                              : used < 70 ? pool + 544 * 1024 + 6912 * (used - 56)
                                          : spare + 6912 * (used - 70);
                    }
                    ++used;
                }
                cache[j] = pos;
                mirror = pos;
            }
        }
        // Keep the last weight of each wave independent of the next wave.
        if (held)
            retire((issued - 1) % 4);
        noc_async_read_set_trid(0);
        if (pending) {
            noc_async_write_barrier();
            pending = 0;
        }
    }
    noc_async_read_barrier();
}
