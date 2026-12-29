// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Target publishes just the routing header after the early 40 KiB payload.
// Draft sends its header and compressed or plain payload in one program.
void kernel_main() {
    constexpr unsigned bytes = get_compile_time_arg_val(0), pages = get_compile_time_arg_val(1);
    constexpr unsigned packets = (bytes + 4095) / 4096;
    constexpr unsigned header_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert((bytes == 1024 && pages == 0) || (bytes == 28672 && pages == 25) ||
                  (bytes == 16384 && pages == 14));
    static_assert(header_bytes <= 256 && header_bytes % 4 == 0);
    constexpr auto args = TensorAccessorArgs<2>();
    auto arg = [](unsigned i) { return get_arg_val<uint32_t>(i); };
    const unsigned count = arg(0), rank = arg(2), chip = arg(6), base = arg(7), port = arg(8);
    const auto flat = TensorAccessor(args, arg(1), 1024);
    const auto src = TensorAccessor(args, arg(4), 1024);
    cb_reserve_back(0, 1);
    const unsigned headers = get_write_ptr(0), tx = headers + 2 * packets * 256, rx = tx + bytes;
    if constexpr (pages) {
        // All streams use the same source. Keep a single immutable TX image.
        for (unsigned k = 0; k < bytes / 1024; ++k)
            noc_async_read(get_noc_addr(k, src), tx + 1024 * k, 1024);
    } else {
        for (unsigned t = 0; t < 4; ++t)
            noc_async_read(get_noc_addr(11 * t, src), tx + 256 * t, 256);
    }
    size_t i = 9 + (pages ? 3 : 4) * count;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(i);
    link.open();
    noc_async_read_barrier();

    // Target headers land in distinct slots on this port. Draft receives
    // independent wire images on separate workers and still copies each.
    unsigned pending = (1u << count) - 1;
    auto receive = [&]() {
        for (unsigned j = 0; j < count; ++j) {
            if (!(pending & (1u << j)))
                continue;
            auto *done = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(arg(11 + 3 * j));
            invalidate_l1_cache();
            if (*done != 1)
                continue;
            noc_semaphore_wait(done, 1);
            if constexpr (pages) {
                const unsigned xy = arg(10 + 3 * j);
                noc_async_read(get_noc_addr(xy & 255, xy >> 8, base), rx + bytes * j, bytes);
            }
            pending ^= 1u << j;
        }
    };
    for (unsigned p = 0; p < packets; ++p) {
        for (unsigned j = 0; j < count; ++j) {
            const unsigned haddr = headers + 256 * (2 * p + j);
            auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(haddr);
            fabric_set_unicast_route(h, chip, arg(9 + 3 * j));
            const unsigned xy = arg(10 + 3 * j);
            const unsigned slot = pages ? base : base + bytes * j;
            const auto dst = get_noc_addr(xy & 255, xy >> 8, slot + 4096 * p, 0);
            constexpr unsigned size = bytes < 4096 ? bytes : 4096;
            if (p + 1 == packets) {
                // Same ordered route as earlier fragments of this image.
                // Flush writes at the receiving EDM before signaling its port.
                const auto sem = get_noc_addr(port & 255, port >> 8, arg(11 + 3 * j), 0);
                h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true},
                                                         size);
            } else {
                h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, size);
            }
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(tx + 4096 * p, size);
            link.send_payload_flush_non_blocking_from_address(haddr, header_bytes);
            if (pending)
                receive();
        }
    }
    auto publish = [&](unsigned ptr, unsigned peer) {
        for (unsigned t = 0; t < 4; ++t)
            noc_async_write(ptr + t * 256, get_noc_addr(t * 44 + peer * 11, flat), 256);
    };
    if (arg(3))
        publish(tx, rank);
    // Keep every packet header and the TX image live through the write fence
    // in close(). Never wait for inbound traffic before all sends are issued.
    link.close();
    while (pending)
        receive();
    if constexpr (pages)
        noc_async_read_barrier();
    for (unsigned j = 0; j < count; ++j) {
        const unsigned ptr = (pages ? rx : base) + bytes * j, peer = arg(9 + 3 * j);
        publish(ptr, peer);
        if constexpr (pages) {
            // Draft's native all_gather consumes only the valid pages.
            const auto payload = TensorAccessor(args, arg(5), 1024);
            const unsigned host = peer - (peer > rank);
            for (unsigned k = 0; k < pages; ++k)
                noc_async_write(ptr + 1024 * (1 + k), get_noc_addr(host * pages + k, payload), 1024);
        }
    }
    noc_async_write_barrier();
    for (unsigned j = 0; j < count; ++j)
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t *>(arg(11 + 3 * j)), 0);
    if constexpr (!pages) {
        // The earlier split program used a separate connection lifetime.
        // Join its flushed completion here, after all header traffic, before
        // allowing gather_pack to consume any peer's activation stripe.
        for (unsigned j = 0; j < count; ++j) {
            auto *done = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(arg(9 + 3 * count + j));
            noc_semaphore_wait(done, 1);
            noc_semaphore_set(done, 0);
        }
    }
}
