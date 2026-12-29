// SPDX-License-Identifier: Apache-2.0
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <cstdio>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

namespace {
constexpr unsigned page = 2048;  // BF16 words
constexpr unsigned pitch = 36 * page;
constexpr unsigned row = 3 * page;
constexpr unsigned blocks = 32 * 24;
constexpr unsigned team_size = 12;  // Caller plus eleven sleeping workers.
}  // namespace

// Each chip's control image is replicated. Only the leading 40 KiB of
// embedding and the eight Engram rows are different on each chip.
extern "C" void pack_controls(uint16_t* joined, const int32_t* tokens, const int32_t* meta, const int32_t* perm,
                              const int32_t* request) {
    for (unsigned chip = 0; chip < 8; ++chip) {
        auto base = joined + pitch * chip;
        auto head = reinterpret_cast<int32_t*>(base + 10 * page);
        std::memcpy(head, tokens, 128);
        std::memcpy(head + 32, meta, 1024);
        std::memcpy(head + 288, perm, 256);
        std::memcpy(head + 352, request, 64);
        head[368] = request[0];
    }
}

namespace {
struct Task {
    const int64_t* idx;
    const uint8_t* valid;
    uint16_t* joined;
    const int32_t* lut;
    const uint8_t *w0, *s0, *w1, *s1;
    int early, workers;
    const uint16_t* embedding;
    const int32_t* tokens;
    int run(unsigned worker) const {
        int error = 0;
        if (!early) {
            // All workers get an adjacent run in final page order. No intermediate
            // sharded image. The lookup never writes the first ten pages.
            const unsigned begin = 256 * worker / workers, end = 256 * (worker + 1) / workers;
            for (unsigned v = begin; v < end; ++v) {
                unsigned c = v / 32, i = v % 32;
                std::memcpy(joined + pitch * c + i * 640, embedding + tokens[i] * 5120 + c * 640, 1280);
            }
        }
        for (unsigned offset = 8 * worker; offset < 2 * blocks; offset += 8 * workers)
            for (unsigned j = offset; j < offset + 8; ++j) {
                const unsigned q = j / 24;
                if (valid[q % 32] != early) continue;
                const auto weights = j < blocks ? w0 : w1;
                const auto scale = j < blocks ? s0 : s1;
                const auto r = idx[j];
                auto dest = joined + (q / 8) * pitch + 11 * page + (q % 8) * row + (j % 24) * 256;
                const auto v = weights + r * 256;
                const auto s = scale + r * 8;
                // The next eight entries of a non-early call belong to another
                // worker. Fetch the next block this worker will actually use.
                const unsigned lookahead = 8 * workers;
                if (j % blocks + lookahead < blocks) {
                    const auto future = idx[j + lookahead];
                    _mm_prefetch(scale + future * 8, _MM_HINT_T0);
                    for (int k = 0; k < 256; k += 64) _mm_prefetch(weights + future * 256 + k, _MM_HINT_T0);
                }
                for (int g = 0; g < 8; ++g) {
                    if (s[g] > 245) {
                        error = 1;
                        break;
                    }
                    const int32_t* table = lut + 256 * s[g];
                    for (int t = 0; t < 32; t += 16) {
                        auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + g * 32 + t));
                        auto data = _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(codes), table, 4);
                        if (_mm512_cmplt_epi32_mask(data, _mm512_setzero_si512())) {
                            error = 1;
                            break;
                        }
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + g * 32 + t), _mm512_cvtepi32_epi16(data));
                    }
                }
            }
        return error;
    }
};
class Pool {
    std::mutex lock;
    std::condition_variable cv;
    bool stop = false;
    unsigned generation = 0;
    alignas(64) std::atomic<unsigned> complete{0};
    alignas(64) Task task{};
    std::array<int, team_size> errors{};
    std::array<std::thread, team_size - 1> threads;

    void loop(unsigned worker) {
        char label[16];
        std::snprintf(label, sizeof(label), "v50-pool-%u", worker);
        pthread_setname_np(pthread_self(), label);
        unsigned seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(lock);
                cv.wait(g, [&] { return stop || seen != generation; });
                if (stop) return;
                seen = generation;
            }
            errors[worker] = task.run(worker);
            complete.fetch_add(1, std::memory_order_acq_rel);
        }
    }

   public:
    Pool() {
        for (unsigned j = 0; j < threads.size(); ++j) threads[j] = std::thread(&Pool::loop, this, j + 1);
    }
    int execute(const Task& job) {
        // Only a published job wakes a worker. There is no timer to outlive this generation.
        {
            std::lock_guard<std::mutex> g(lock);
            task = job;
            complete.store(0, std::memory_order_relaxed);
            ++generation;
        }
        cv.notify_all();
        errors[0] = task.run(0);
        // Keep the common near-simultaneous finish cheap, then yield to runnable peers.
        for (unsigned n = 0; complete.load(std::memory_order_acquire) != threads.size(); ++n) {
            if (n < 128) _mm_pause();
            else sched_yield();
        }
        int e = 0;
        for (auto status : errors) e |= status;
        return e;
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> g(lock);
            stop = true;
        }
        cv.notify_all();
        for (auto& thread : threads) thread.join();
    }
};
Pool& pool() {
    static Pool workers;
    return workers;
}
}  // namespace
extern "C" void start_workers() { (void)pool(); }
extern "C" int lookup(const int64_t* idx, const uint8_t* valid, uint16_t* joined, const int32_t* lut, const uint8_t* w0,
                      const uint8_t* s0, const uint8_t* w1, const uint8_t* s1, int64_t n0, int64_t n1, int early,
                      const uint16_t* embedding, const int32_t* tokens) {
    for (unsigned j = 0; j < 2 * blocks; ++j)
        if (idx[j] < 0 || idx[j] >= (j < blocks ? n0 : n1)) return -1;
    Task job{idx, valid, joined, lut, w0, s0, w1, s1, early, early ? 1 : int(team_size), embedding, tokens};
    return early ? job.run(0) : pool().execute(job);
}

// Compact upload contains four live anchors, one immutable noise vector
// and 72 words of metadata per chip. No change to device row indexing.
extern "C" int pack_draft(const int64_t* rows, const int64_t* tokens, const int64_t* positions,
                          const uint16_t* embedding, int32_t* ids, int32_t* anchors, uint16_t* dst, int n, int vocab,
                          int noise) {
    if (n < 1 || n > 4 || noise < 0 || noise >= vocab) return -1;
    std::memset(ids, 0xff, 256);
    std::memset(anchors, 0, 32);
    for (int j = 0; j < n; j++) {
        if (uint64_t(rows[j]) >= 4 || uint64_t(tokens[j]) >= uint64_t(vocab)) return -2;
        ids[j] = rows[j];
        anchors[j] = tokens[j];
        for (int k = 0; k < 5; k++) ids[32 + j * 5 + k] = positions[rows[j]] - 3968 + k;
    }
    for (int chip = 0; chip < 8; chip++) {
        auto ptr = dst + chip * 6 * 640;
        for (int j = 0; j < 4; j++) {
            auto word = j < n ? anchors[j] : noise;
            std::memcpy(ptr + 640 * j, embedding + 5120ULL * word + 640 * chip, 1280);
        }
        std::memcpy(ptr + 5 * 640, ids, 256);
        std::memcpy(ptr + 5 * 640 + 128, anchors, 32);
    }
    return 0;
}

extern "C" int decode_draft(const uint32_t* src, int n, int64_t* out) {
    if (n < 1 || n > 4 || src[0] >= uint32_t(1) << 31) return -1;
    for (int chip = 1; chip < 8; chip++)
        if (std::memcmp(src, src + 48 * chip, 192)) return chip;
    for (int s = 0; s < n; s++) {
        for (int j = 0; j < 5; j++) out[s * 5 + j] = src[j * 8 + s];
        out[20 + s] = src[40 + s];
    }
    return 0;
}

extern "C" void match_rows(const int64_t* predicted, const int64_t* actual, uint8_t* valid) {
    for (int i = 0; i < 32; ++i) {
        if (!valid[i]) continue;
        for (int j : {i * 24, i * 24 + 768})
            if (std::memcmp(predicted + j, actual + j, 24 * sizeof(int64_t))) valid[i] = 0;
    }
}
