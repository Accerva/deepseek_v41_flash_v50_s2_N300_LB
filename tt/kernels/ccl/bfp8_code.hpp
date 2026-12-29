// SPDX-License-Identifier: Apache-2.0
#pragma once

// 136 words (32 exponent bytes + 512 mantissas) per page. The first 8 checks are the binary word index,
// the next two are independent copies of total parity. All 32 bit
// positions are protected in parallel. The last check gives odd column
// weight, so any two bit errors in the same lane can be detected.
inline void bfp8_page_code(const volatile tt_l1_ptr uint32_t *src, volatile tt_l1_ptr uint32_t *code) {
    uint32_t total = 0, rows[5] = {}, cols[8] = {};
    for (uint32_t r = 0; r < 17; r++) {
        uint32_t v = 0;
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 8; c++) {
            uint32_t x = src[8 * r + c];
            v ^= x;
            cols[c] ^= x;
        }
        total ^= v;
#pragma GCC unroll 5
        for (uint32_t b = 0; b < 5; b++)
            rows[b] ^= v & (0u - ((r >> b) & 1u));
    }
    code[0] = cols[1] ^ cols[3] ^ cols[5] ^ cols[7];
    code[1] = cols[2] ^ cols[3] ^ cols[6] ^ cols[7];
    code[2] = cols[4] ^ cols[5] ^ cols[6] ^ cols[7];
    for (uint32_t b = 0; b < 5; b++)
        code[b + 3] = rows[b];
    code[8] = total;
    code[9] = total;
    uint32_t check = total;
    for (uint32_t b = 0; b < 8; b++)
        check ^= code[b];
    code[10] = check;
    for (uint32_t b = 11; b < 16; b++)
        code[b] = 0;
}
