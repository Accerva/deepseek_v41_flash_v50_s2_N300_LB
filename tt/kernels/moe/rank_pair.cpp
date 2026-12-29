// SPDX-License-Identifier: Apache-2.0
// Read the LUT and bias once for four sets of eight rows.
#include "api/dataflow/dataflow_api.h"
// FP32 to signed Q24. Saturate outside the score LUT domain.
static inline int32_t fixed(uint32_t v) {
    int32_t e = int32_t((v >> 23) & 255) - 127;
    uint32_t m = 0x800000 | (v & 0x7fffff);
    int32_t n = e > 4 ? (32 << 24) : e >= -1 ? m << (1 + e) : e < -24 ? 0 : m >> (-1 - e);
    return v >> 31 ? -n : n;
}
// Every producer owns one disjoint 128-byte slot. W reduces the same
// eight lists and emits only the 32-byte rows consumed by dispatch_header.
static inline void publish_row(uint32_t p, uint32_t row, uint32_t dst, uint32_t enabled) {
    constexpr auto a = TensorAccessorArgs<6>();
    const auto packet = TensorAccessor(a, dst, 1024);
    auto in = (volatile tt_l1_ptr uint32_t *)p;
    auto out = (volatile tt_l1_ptr uint16_t *)(p + 1024);
    uint32_t index[8] = {}, prob[6], sum = 0;
    for (uint32_t k = 0; k < 6; k++) {
        uint32_t best = 0, part = 0;
        for (uint32_t j = 0; j < 8; j++) {
            uint32_t v = in[j * 32 + index[j]];
            if (v > best) {
                best = v;
                part = j;
            }
        }
        uint32_t pos = part * 32 + index[part];
        index[part] += 3;
        out[k] = in[pos + 2];
        prob[k] = in[pos + 1];
        sum += prob[k];
    }
    for (uint32_t k = 0; k < 6; k++) {
        // 1.5 * prob / sum, round to bfloat16.
        uint32_t m = 3 * prob[k], e = 126;
        while (m < sum && e > 0) {
            m <<= 1;
            e--;
        }
        while (m >= 2 * sum) {
            m >>= 1;
            e++;
        }
        uint32_t mant = 0, rem = m - sum;
        for (int j = 0; j < 7; j++) {
            rem <<= 1;
            mant <<= 1;
            if (rem >= sum) {
                mant++;
                rem -= sum;
            }
        }
        out[k + 6] = (e << 7) + mant + (2 * rem > sum || (2 * rem == sum && (mant & 1)));
    }
    for (int k = 12; k < 16; k++)
        out[k] = 0;
    if (!(enabled & (1u << (row % 8))))
        for (unsigned k = 0; k < 6; ++k)
            out[k] = 0xffff;
    noc_async_write(p + 1024, get_noc_addr(11 * (row / 8), packet) + 32 * (row % 8), 32);
    noc_async_write_barrier();
}

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<6>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 4096);
    const auto lut = TensorAccessor(a, get_arg_val<uint32_t>(1), 16384);
    const auto bias = TensorAccessor(a, get_arg_val<uint32_t>(2), 192);
    constexpr unsigned fused_args = 7;
    const auto ready = get_arg_val<uint32_t>(fused_args + 4);
    uint32_t id = get_arg_val<uint32_t>(4), row = id / 8, part = id % 8;
    constexpr uint32_t side = get_compile_time_arg_val(4);
    constexpr uint32_t lanes = get_compile_time_arg_val(5);
    static_assert(lanes == 4);
    cb_reserve_back(side, 1);
    auto p = get_write_ptr(side);
    // Reload on every layer-zero pass, including the first guard replay.
    // Side 1 still reads privately on that pass. Only after the program fence
    // do the two DMs share the same immutable 16 KiB replica.
    const bool fill = get_arg_val<uint32_t>(6);
    const bool resident = id >= 3;
    const auto lut_base = resident && (!fill || side == 0) ? get_arg_val<uint32_t>(5) : p;
    if (fill || !resident)
        noc_async_read(get_noc_addr((id + side * 5) % get_compile_time_arg_val(3), lut), lut_base, 16384);
    noc_async_read(get_noc_addr(part, bias), p + 16384, 192);
    const bool branch = id >= 32 && id < 41;
    if constexpr (side == 1) {
        if (branch) {
            cb_reserve_back(2, 8);
            for (unsigned half = 0; half < 2; ++half) {
                const auto src = TensorAccessor(a, get_arg_val<uint32_t>(fused_args + 1 + half), 2048);
                for (unsigned i = 0; i < 4; ++i)
                    noc_async_read(get_noc_addr(i * 9 + id - 32, src),
                                   get_write_ptr(2) + (4 * half + i) * 2048, 2048);
            }
        }
    } else if (id < 32) {
        const auto enabled = TensorAccessor(a, get_arg_val<uint32_t>(fused_args), 32);
        noc_async_read(get_noc_addr(0, enabled), p + 28000, 32);
    }
    // CB0 is scratch only. Its pointers never advance on either DM.
    // The rank lists occupy disjoint 128-byte slots in the last 4 KiB.
    if constexpr (side == 1)
        cb_reserve_back(0, 1);
    const auto mailbox = get_write_ptr(0) + 28672;
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t parts = get_compile_time_arg_val(1);
    constexpr bool compact = get_compile_time_arg_val(2);
    for (uint32_t lane = side; lane < lanes; lane += 2) {
        for (uint32_t k = 0; k < K; k++)
            for (uint32_t group = 0; group < 3; group++) {
                uint32_t face = part * 3 + group;
                uint64_t base = get_noc_addr(k * 12 + face / 2, x) + (face % 2) * 1024 + 64 * row + 2048 * (lane / 2) +
                                512 * (lane % 2);
                for (uint32_t i = 0; i < parts; i++)
                    noc_async_read(base + (i == 2 ? 2048 : i * 512), p + 16640 + k * parts * 192 + group * 64 + i * 192,
                                   64);
            }
        noc_async_read_barrier();
        if constexpr (side == 1)
            if (branch && lane == 1)
                cb_push_back(2, 8);
        auto table = (volatile tt_l1_ptr uint32_t *)lut_base;
        auto b = (volatile tt_l1_ptr uint32_t *)(p + 16384);
        auto logits = (volatile tt_l1_ptr uint32_t *)(p + 16640);
        auto out = (volatile tt_l1_ptr uint32_t *)(p + 26624);
        for (uint32_t j = 0; j < 8; j++)
            out[j * 3] = 0;
        uint32_t ranking[8] = {};
        auto probs = (volatile tt_l1_ptr uint32_t *)(p + 26880);
        for (uint32_t c = 0; c < 48; c++) {
            int32_t q = 5 << 24;
            for (uint32_t k = 0; k < parts * K; k++)
                q += fixed(logits[c + 48 * k]);
            q = q<0 ? 0 : q>(4094 << 16) ? (4094 << 16) : q;
            uint32_t i = q >> 16;
            uint32_t score = table[i] + (((table[i + 1] - table[i]) * (q & 65535) + 32768) >> 16);
            uint32_t v = b[c] + ((score + 8) >> 4);
            if constexpr (compact) {
                // Q20 biased score below 64, then six bits for stable tie order.
                const uint32_t key = (v << 6) | (63 - c);
                if (key <= ranking[7])
                    continue;
                probs[c] = score;
                int j = 7;
                while (j > 0 && key > ranking[j - 1]) {
                    ranking[j] = ranking[j - 1];
                    j--;
                }
                ranking[j] = key;
                continue;
            }
            if (v <= out[21])
                continue;
            int j = 7;
            while (j > 0 && v > out[3 * j - 3]) {
                for (int t = 0; t < 3; t++)
                    out[3 * j + t] = out[3 * j - 3 + t];
                j--;
            }
            out[j * 3] = v;
            out[j * 3 + 1] = score;
            out[j * 3 + 2] = part * 48 + c;
        }
        if constexpr (compact) {
            for (uint32_t j = 0; j < 8; j++) {
                const uint32_t c = 63 - (ranking[j] & 63);
                out[j * 3] = ranking[j] >> 6;
                out[j * 3 + 1] = probs[c];
                out[j * 3 + 2] = part * 48 + c;
            }
        }
        // Old DRAM slot was 64*lane + id == 8*(8*lane + row) + part.
        const unsigned x = 18 + row, y = 18 + lane;
        noc_async_write(p + 26624, get_noc_addr(x, y, mailbox + 128 * part), 128);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, ready), 1);
    }
    noc_async_atomic_barrier();
    if constexpr (side == 0) {
        if (id < 32) {
            auto *done = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(ready);
            noc_semaphore_wait(done, 8);
            noc_semaphore_set(done, 0);
            const auto mask = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(p + 28000);
            publish_row(mailbox, id, get_arg_val<uint32_t>(3), mask[id / 8]);
        } else if (branch) {
            const auto out = TensorAccessor(a, get_arg_val<uint32_t>(fused_args + 3), 2048);
            cb_wait_front(16, 1);
            noc_async_write(get_read_ptr(16), get_noc_addr(id - 32, out), 2048);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
