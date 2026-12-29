// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>

struct Input {
    int anchor, position, draft_count, alternate, suffix_count, confidence, second_suffix, draft[5], suffix[6];
};
// Interleave four independent request trees. Preserve the first parent/token pair when two proposals agree.
extern "C" int build_tree(const Input* in, int* tok, int* meta, int* perm, int vocab) {
    for (int s = 0; s < 4; s++) {
        auto& u = in[s];
        if (u.draft_count < 0 || u.draft_count > 5 || u.suffix_count < 0 || u.suffix_count > 6 || u.position < 4096 ||
            u.position > 4216)
            return -1;
        int n = 0;
        auto push = [&](int par, int t, bool pad = false) {
            int pq = par * 4 + s;
            for (int j = 1; j < n && !pad; j++)
                if (tok[4 * j + s] == t && (meta[8 * (4 * j + s) + 5] >> 16) == pq) return j;
            if (n == 8) return -1;
            int slot = n++, q = 4 * slot + s;
            tok[q] = t;
            auto m = meta + 8 * q;
            m[0] = 120;
            m[1] = 8;
            m[2] = (1 << slot) | (slot ? meta[8 * pq + 2] : 0);
            m[3] = 512;
            m[4] = slot ? meta[8 * pq + 4] + 1 : 0;
            m[5] = s + (pq << 16);
            m[6] = slot;
            m[7] = u.position;
            return slot;
        };
        auto chain = [&](const int* v, int len) {
            for (int j = 0, p = 0; j < len && p >= 0; j++) p = push(p, v[j]);
        };
        push(0, u.anchor);
        if (u.suffix_count && u.confidence >= 3) {
            chain(u.suffix, std::min(u.suffix_count, 5));
            if (u.draft_count && n < 8) push(0, u.draft[0]);
            if (u.second_suffix >= 0 && n < 8) push(0, u.second_suffix);
            if (u.alternate >= 0 && n < 8) push(0, u.alternate);
            if (n < 8 && u.suffix_count > 5) chain(u.suffix, 6);
            if (n < 8) chain(u.draft, u.draft_count);
        } else {
            chain(u.draft, u.draft_count);
            if (u.suffix_count && n < 8) push(0, u.suffix[0]);
            if (u.alternate >= 0 && n < 8) push(0, u.alternate);
            if (u.suffix_count > 1 && n < 8) chain(u.suffix, 2);
        }
        while (n < 8) push(0, u.anchor, true);
    }
    for (int i = 0; i < 32; i++) {
        if (tok[i] < 0 || tok[i] >= vocab) return i + 1;
        int j = i;
        for (; j > 0 && tok[perm[j - 1]] > tok[i]; j--) perm[j] = perm[j - 1];
        perm[j] = i;
    }
    for (int i = 0; i < 32; i++) perm[32 + perm[i]] = i;
    return 0;
}
extern "C" void hash_tree(const int* tokens, const int* meta, const int64_t* map, const int64_t* hist,
                          const int64_t* mult, const int64_t* prime, const int64_t* off, int64_t* out, int width,
                          int stride) {
    int heads = 24 / (width - 1);
    for (int q = 0; q < 32; q++) {
        int s = q % 4, bp = meta[8 * q + 7], depth = meta[8 * q + 4];
        uint64_t v[2] = {};
        for (int i = 0, par = q; i < width; i++) {
            int64_t t = i <= depth ? map[tokens[par]] : hist[s * stride + bp + depth - i];
            par = meta[par * 8 + 5] >> 16;
            for (int l = 0; l < 2; l++) {
                v[l] ^= uint64_t(t) * mult[l * width + i];
                if (!i) continue;
                for (int j = 0; j < heads; j++) {
                    int k = (i - 1) * heads + j;
                    int64_t p = prime[24 * l + k], x = int64_t(v[l]) % p;
                    out[(32 * l + q) * 24 + k] = (x < 0 ? x + p : x) + off[24 * l + k];
                }
            }
        }
    }
}
