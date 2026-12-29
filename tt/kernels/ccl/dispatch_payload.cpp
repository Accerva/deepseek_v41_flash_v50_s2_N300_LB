// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Launch the four activation stripes while the router computes its decisions.
// The final fragment flushes this stream and signals its own completion.
// No receive ordering across the two Dispatch programs is assumed.
void kernel_main() {
    constexpr unsigned header_bytes = sizeof(PACKET_HEADER_TYPE);
    static_assert(get_compile_time_arg_val(0) == 4 && header_bytes <= 256 && header_bytes % 4 == 0);
    constexpr auto a = TensorAccessorArgs<1>();
    auto arg = [](unsigned i) { return get_arg_val<uint32_t>(i); };
    const auto src = TensorAccessor(a, arg(0), 1024);
    const unsigned chip = arg(1), count = arg(2), base = arg(3), port = arg(4);
    cb_reserve_back(0, 1);
    const unsigned headers = get_write_ptr(0), scratch = headers + 20 * 256;
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned j = 0; j < 10; ++j)
            noc_async_read(get_noc_addr(t * 80 + chip * 10 + j, src), scratch + 1024 * (t * 10 + j), 1024);
    size_t i = 5 + 3 * count;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(i);
    link.open();
    noc_async_read_barrier();
    // A shared physical writer alternates the two logical streams by packet.
    // The source is identical for both, and remains read-only through close.
    for (unsigned p = 0; p < 10; ++p) {
        for (unsigned j = 0; j < count; ++j) {
            const unsigned haddr = headers + 256 * (2 * p + j);
            auto *h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE *>(haddr);
            fabric_set_unicast_route(h, chip, arg(5 + 3 * j));
            const unsigned xy = arg(6 + 3 * j);
            const auto dst = get_noc_addr(xy & 255, xy >> 8, base + p * 4096, 0);
            if (p == 9) {
                const auto sem = get_noc_addr(port & 255, port >> 8, arg(7 + 3 * j), 0);
                h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true},
                                                         4096);
            } else {
                h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, 4096);
            }
            link.wait_for_empty_write_slot();
            link.send_payload_without_header_non_blocking_from_address(scratch + p * 4096, 4096);
            link.send_payload_flush_non_blocking_from_address(haddr, header_bytes);
        }
    }
    link.close();
}
