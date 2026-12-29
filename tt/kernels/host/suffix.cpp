// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_ngram(const int32_t* p, int n) {
    uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < n; ++i) {
        h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x517cc1b727220a95ULL * (i + 1)));
    }
    return h ? h : 1ULL;
}

struct Slot {
    uint64_t hash;
    int32_t pos1;  // newest match end-position (index of first continuation token)
    int32_t pos2;  // second newest match end-position (-1 if none)
};

struct RowIndex {
    std::vector<int32_t> seq;
    std::vector<Slot> table;
    uint32_t mask = 0;
    uint32_t used = 0;

    void init_table(size_t min_cap) {
        size_t cap = 1024;
        while (cap < min_cap) cap <<= 1;
        table.assign(cap, Slot{0ULL, -1, -1});
        mask = static_cast<uint32_t>(cap - 1);
        used = 0;
    }

    void rehash() {
        size_t new_cap = table.size() * 2;
        std::vector<Slot> nt(new_cap, Slot{0ULL, -1, -1});
        uint32_t nmask = static_cast<uint32_t>(new_cap - 1);
        for (const auto& s : table) {
            if (!s.hash) continue;
            uint32_t idx = static_cast<uint32_t>(s.hash) & nmask;
            while (nt[idx].hash) idx = (idx + 1) & nmask;
            nt[idx] = s;
        }
        table.swap(nt);
        mask = nmask;
    }

    inline void insert_key(uint64_t h, int32_t pos) {
        if ((used + 1) * 10 >= table.size() * 7) rehash();
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        while (true) {
            Slot& s = table[idx];
            if (s.hash == 0ULL) {
                s.hash = h;
                s.pos1 = pos;
                s.pos2 = -1;
                ++used;
                return;
            }
            if (s.hash == h) {
                if (s.pos1 != pos) {
                    s.pos2 = s.pos1;
                    s.pos1 = pos;
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline const Slot* find_key(uint64_t h) const {
        if (table.empty()) return nullptr;
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        while (true) {
            const Slot& s = table[idx];
            if (s.hash == 0ULL) return nullptr;
            if (s.hash == h) return &s;
            idx = (idx + 1) & mask;
        }
    }

    inline bool exact_match(int32_t pos, const int32_t* query, int n) const {
        if (pos < n) return false;
        const int32_t* base = seq.data() + (pos - n);
        for (int i = 0; i < n; ++i) {
            if (base[i] != query[i]) return false;
        }
        return true;
    }
};

struct SuffixPool {
    int batch;
    int min_n;
    int max_n;
    std::vector<RowIndex> rows;
};

}  // namespace

extern "C" {

void* suffix_create(int batch, int min_n, int max_n) {
    auto* p = new SuffixPool();
    p->batch = batch;
    p->min_n = min_n;
    p->max_n = max_n;
    p->rows.resize(batch);
    for (auto& r : p->rows) r.init_table(2048);
    return p;
}

void suffix_destroy(void* handle) { delete static_cast<SuffixPool*>(handle); }

void suffix_reset_row(void* handle, int row, const int32_t* tokens, int len) {
    auto* p = static_cast<SuffixPool*>(handle);
    if (row < 0 || row >= p->batch) return;
    auto& r = p->rows[row];
    r.seq.assign(tokens, tokens + len);
    int n_span = (p->max_n - p->min_n + 1);
    size_t est = static_cast<size_t>(std::max(len, 64)) * static_cast<size_t>(n_span) * 2;
    r.init_table(std::min<size_t>(est, 1ULL << 23));
    const int32_t* data = r.seq.data();
    for (int n = p->min_n; n <= p->max_n; ++n) {
        for (int i = 0; i <= len - n - 1; ++i) {
            uint64_t h = hash_ngram(data + i, n);
            r.insert_key(h, i + n);
        }
    }
}

void suffix_append_tokens(void* handle, int row, const int32_t* new_tokens, int count) {
    auto* p = static_cast<SuffixPool*>(handle);
    if (row < 0 || row >= p->batch) return;
    auto& r = p->rows[row];
    for (int c = 0; c < count; ++c) {
        int cur_len = static_cast<int>(r.seq.size());
        r.seq.push_back(new_tokens[c]);
        const int32_t* data = r.seq.data();
        for (int n = p->min_n; n <= p->max_n; ++n) {
            if (cur_len >= n) {
                uint64_t h = hash_ngram(data + cur_len - n, n);
                r.insert_key(h, cur_len);
            }
        }
    }
}

int suffix_lookup_row(void* handle, int row, int draft_len, int32_t* out_tokens, int32_t* out_lens,
                      int32_t* out_match_n) {
    auto* p = static_cast<SuffixPool*>(handle);
    out_lens[0] = out_lens[1] = 0;
    out_match_n[0] = out_match_n[1] = 0;
    for (int i = 0; i < 2 * draft_len; ++i) out_tokens[i] = -1;
    if (row < 0 || row >= p->batch) return 0;

    const auto& r = p->rows[row];
    const int L = static_cast<int>(r.seq.size());
    const int32_t* data = r.seq.data();
    int found = 0;
    int32_t first_tok0 = -1;

    for (int n = p->max_n; n >= p->min_n && found < 2; --n) {
        if (L < n) continue;
        const int32_t* q = data + (L - n);
        uint64_t h = hash_ngram(q, n);
        const Slot* s = r.find_key(h);
        if (!s) continue;
        const int32_t cands[2] = {s->pos1, s->pos2};
        for (int ci = 0; ci < 2 && found < 2; ++ci) {
            int32_t pos = cands[ci];
            if (pos < 0 || pos >= L) continue;
            if (!r.exact_match(pos, q, n)) continue;
            int32_t first_tok = data[pos];
            if (found == 1 && first_tok == first_tok0) continue;
            int clen = std::min(draft_len, L - pos);
            int32_t* dst = out_tokens + found * draft_len;
            for (int k = 0; k < clen; ++k) dst[k] = data[pos + k];
            out_lens[found] = clen;
            out_match_n[found] = n;
            if (found == 0) first_tok0 = first_tok;
            ++found;
        }
    }
    return found;
}

void suffix_lookup_batch(void* handle, const int32_t* row_ids, int n_rows, int draft_len, int32_t* out_tokens,
                         int32_t* out_lens, int32_t* out_match_n, int32_t* out_n_branches) {
    for (int i = 0; i < n_rows; ++i) {
        out_n_branches[i] = suffix_lookup_row(handle, row_ids[i], draft_len, out_tokens + i * 2 * draft_len,
                                              out_lens + i * 2, out_match_n + i * 2);
    }
}

}  // extern "C"
