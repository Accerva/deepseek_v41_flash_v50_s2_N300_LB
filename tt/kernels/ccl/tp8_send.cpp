// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// One transmitter per TP8 multicast branch, using the same qualified
// first hops as gather_multicast. No host buffers or intermediate workers.
void kernel_main() {
    constexpr unsigned pages = get_compile_time_arg_val(0);
    constexpr unsigned step = get_compile_time_arg_val(1);
    constexpr unsigned stride = get_compile_time_arg_val(3);
    constexpr unsigned width = (step * stride + 4095) / 4096;
    constexpr unsigned header_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert(step > 0 && step * stride <= 36 * 1024 && stride % 32 == 0);
    static_assert(pages > 0 && pages <= 4 * step && header_bytes <= 256 && header_bytes % 4 == 0);
    auto arg = [](unsigned i) { return get_arg_val<uint32_t>(i); };
    constexpr auto fmt = TensorAccessorArgs<2>();
    const auto src = TensorAccessor(fmt, arg(0), stride);
    const unsigned staging = arg(1), rx = arg(2), done = arg(3), worker = arg(4);
    auto fetch = [&](unsigned start) {
        const unsigned end = start + 2 * step < pages ? start + 2 * step : pages;
        for (unsigned i = start; i < end; ++i)
            noc_async_read(get_noc_addr(i, src), staging + (i - start) * stride, stride);
    };
    fetch(0);
    size_t index = 11;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    link.open();
    cb_reserve_back(0, 1);
    const unsigned headers = get_write_ptr(0);
    auto *route = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(headers);
    fabric_set_mcast_route(route, arg(5), arg(6), arg(7), arg(8), arg(9), arg(10));
    for (unsigned lane = 0; lane * step < pages; ++lane) {
        // Workers 36..38 reuse their low 72 KiB only after the previous
        // local DMA has drained. Headers are immutable for the full program.
        if (lane == 2) {
            noc_async_write_barrier();
            fetch(2 * step);
        }
        const unsigned from = staging + (lane & 1u) * step * stride;
        const unsigned bytes = (pages - lane * step < step ? pages - lane * step : step) * stride;
        const unsigned x = 18 + worker % 8, y = 18 + worker / 8 + lane;
        const auto signal = get_noc_addr(x, y, done, 0);
        const auto base = get_noc_addr(x, y, rx, 0);
        if (!(lane & 1u))
            noc_async_read_barrier();
        for (unsigned packet = 0; packet * 4096 < bytes; ++packet) {
            const unsigned haddr = headers + (1 + lane * width + packet) * 256;
            auto *out = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(haddr);
            auto *words = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(headers);
#pragma GCC unroll 16
            for (unsigned w = 0; w < header_bytes / 4; ++w)
                out[w] = words[w];
            auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(haddr);
            const unsigned off = packet * 4096;
            const unsigned part = bytes - off < 4096 ? bytes - off : 4096;
            const auto dst = base + off;
            // Each lane has its own receiver. The last fragment flushes
            // that lane's ordered writes before its completion increment.
            if (off + part == bytes)
                h->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, signal, 1, true}, part);
            else
                h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, part);
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(from + off, part);
            link.send_payload_flush_non_blocking_from_address(haddr, header_bytes);
        }
    }
    link.close();
}
