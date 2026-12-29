// SPDX-License-Identifier: Apache-2.0
#pragma once

// Only the nine incoming slots (4..12) require two receive buffers. The local
// producer slots, temporary sum and TX staging are private to the current CQ op.
template <unsigned Waves>
static inline unsigned rs_receive_offset(unsigned mode, unsigned wave, unsigned slot) {
    static_assert(Waves == 1 || Waves == 4);
    const unsigned page = wave * 9 + slot - 4;
    if constexpr (Waves == 1) {
        // O_B after O_A and the 160 KiB Draft flash window. The existing
        // local FP32 output for the residual is kept at 256 KiB.
        return (160 + 36 * (mode & 1)) * 1024 + page * 4096;
    }
    // W2 even and odd use different physical workers at identical offsets.
    // 4K uses three 48 KiB regions below both the relocated W13 buffer
    // and the remote W2 cache. Leave 16 KiB per wave for local producers.
    if (mode & 2)
        return (80 + 16 * (page / 12)) * 1024 + page * 4096;
    // Long pool skips the persistent KV region and ends before the split ring.
    return (272 + (page >= 28 ? 160 : 0)) * 1024 + page * 4096;
}
