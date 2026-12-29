// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// A single 64 B vote per chip. The next slot reads its own local embedding table.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto vote = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    unsigned base = get_arg_val<uint32_t>(1), ready = get_arg_val<uint32_t>(2);
    unsigned voted = get_arg_val<uint32_t>(3);
    unsigned xy = get_arg_val<uint32_t>(6);
    unsigned chip = get_arg_val<uint32_t>(7), owner = get_arg_val<uint32_t>(8);
    unsigned peer = get_arg_val<uint32_t>(9), mesh = get_arg_val<uint32_t>(10);
    unsigned east = get_arg_val<uint32_t>(11), west = get_arg_val<uint32_t>(12);
    unsigned north = get_arg_val<uint32_t>(13), south = get_arg_val<uint32_t>(14);
    unsigned count = get_arg_val<uint32_t>(15);
    cb_reserve_back(5, 1);
    auto h = (volatile tt_l1_ptr PACKET_HEADER_TYPE *)get_write_ptr(5);
    unsigned p = get_write_ptr(5) + 512;
    noc_async_read(get_noc_addr(0, vote), p, 64);
    size_t index = 16 + 3 * count;
    auto link = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(index);
    link.open();
    for (unsigned j = 0; j < count; j++) {
        unsigned id = get_arg_val<uint32_t>(16 + 3 * j), m = get_arg_val<uint32_t>(17 + 3 * j);
        unsigned w = get_arg_val<uint32_t>(18 + 3 * j);
        fabric_set_unicast_route(h, id, m);
        h->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(w & 255, w >> 8, ready, 0), 1, true});
        link.wait_for_empty_write_slot();
        link.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
    }
    noc_async_read_barrier();
    unsigned rx = xy & 255, ry = xy >> 8;
    if (owner) {
        noc_async_write(p, get_noc_addr(rx, ry, base + 64 * chip), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, voted), 1);
    }
    auto wait = [](unsigned sem, unsigned n) {
        auto word = (volatile tt_l1_ptr uint32_t *)sem;
        noc_semaphore_wait(word, n);
        noc_semaphore_set(word, 0);
    };
    wait(ready, count);
    auto target = get_noc_addr(rx, ry, base + 64 * chip, 0);
    auto signal = get_noc_addr(rx, ry, voted, 0);
    fabric_set_mcast_route(h, peer, mesh, east, west, north, south);
    h->to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader{target, signal, 1, true}, 64);
    link.wait_for_empty_write_slot();
    link.send_payload_without_header_non_blocking_from_address(p, 64);
    link.send_payload_flush_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
    link.close();
    noc_async_atomic_barrier();
}
