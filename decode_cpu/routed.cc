// BF16 storage and FP32 arithmetic on Ice Lake, where AVX512_BF16 is absent.
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>

namespace {
constexpr int D = 2048, I = 1408, K = 6, E = 64;
constexpr int bytes_per_value = sizeof(uint16_t);
static_assert(bytes_per_value == 2);
constexpr int M = D * I;
constexpr int Stage1 = 64, Stage2 = 128, A = I / Stage1, B = D / Stage2;
static_assert(I % Stage1 == 0 && D % Stage2 == 0);

// Each 128-bit lane of unpacklo/hi holds four FP32 values. Rearrange the
// input once rather than permuting the expanded weights in every dot product.
inline void pack32(const float* x, float* dst) {
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    _mm512_storeu_ps(dst, _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(2,0,2,0)));
    _mm512_storeu_ps(dst + 16, _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(3,1,3,1)));
}

template <int N, bool Dual>
inline void dot4(const float* __restrict__ x, const uint16_t* w, float* out, float* up = nullptr) {
    constexpr int rows = Dual ? 8 : 4;
    __m512 l[rows], h[rows];
    for (int r = 0; r < rows; ++r) l[r] = h[r] = _mm512_setzero_ps();
    for (int j = 0; j < N; j += 32) {
        const __m512 x0 = _mm512_loadu_ps(x + j);
        const __m512 x1 = _mm512_loadu_ps(x + j + 16);
        #pragma GCC unroll 8
        for (int r = 0; r < rows; ++r) {
            const uint16_t* row = w + ((r < 4) ? r * N : M + (r - 4) * N);
            const __m512i v = _mm512_loadu_si512(row + j);
            const __m512 a = _mm512_castsi512_ps(_mm512_unpacklo_epi16(_mm512_setzero_si512(), v));
            const __m512 b = _mm512_castsi512_ps(_mm512_unpackhi_epi16(_mm512_setzero_si512(), v));
            l[r] = _mm512_fmadd_ps(a, x0, l[r]);
            h[r] = _mm512_fmadd_ps(b, x1, h[r]);
        }
    }
    #pragma GCC unroll 8
    for (int r = 0; r < rows; ++r) {
        const float value = _mm512_reduce_add_ps(_mm512_add_ps(l[r], h[r]));
        if (r < 4) out[r] = value;
        else up[r - 4] = value;
    }
}

struct alignas(64) Job {
    std::atomic<int> left{A}, ready{-1};
};

// A thread-local workspace survives repeated calls on the decode worker.
struct Workspace {
    std::unique_ptr<float[]> mem;
    std::unique_ptr<Job[]> jobs;
    int capacity = 0;
    void ensure(int n) {
        if (capacity >= n) return;
        mem.reset(new float[n * (D + K * (I + D))]);
        jobs.reset(new Job[n * K]);
        capacity = n;
    }
};
}  // namespace

extern "C" int routed(const float* x, const int64_t* ids, const float* weights,
                      const uint16_t* bank, float* y, int n, int threads) {
    const int count = n * K;
    for (int i = 0; i < count; ++i) if (ids[i] < 0 || ids[i] >= E) return 1;
    thread_local Workspace ws;
    try { ws.ensure(n); } catch (const std::bad_alloc&) { return 2; }
    float* packed = ws.mem.get();
    float* z = packed + n * D;
    float* down = z + count * I;
    Job* jobs = ws.jobs.get();
    for (int i = 0; i < count; ++i) {
        jobs[i].left.store(A, std::memory_order_relaxed);
        jobs[i].ready.store(-1, std::memory_order_relaxed);
    }
    for (int i = 0; i < n * D; i += 32) pack32(x + i, packed + i);
    alignas(64) std::atomic<int> next{0};
    alignas(64) std::atomic<int> tail{0};

    #pragma omp parallel num_threads(threads)
    {
        int j;
        while ((j = next.fetch_add(1, std::memory_order_relaxed)) < count * A) {
            const int e = j / A, row = j % A * Stage1;
            const uint16_t* w = bank + ids[e] * 3 * M;
            const float* xp = packed + (e / K) * D;
            float g[Stage1], u[Stage1];
            for (int i = 0; i < Stage1; i += 4)
                dot4<D, true>(xp, w + (row+i) * D, g+i, u+i);
            for (int i = 0; i < Stage1; ++i)
                g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            for (int i = 0; i < Stage1; i += 32)
                pack32(g+i, z + e * I + row + i);
            // Publish a (token, expert) only after its own gate/up tiles
            // complete. No global barrier between the two projection stages.
            if (jobs[e].left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                int t = tail.fetch_add(1, std::memory_order_relaxed);
                jobs[t].ready.store(e, std::memory_order_release);
            }
        }
        for (; j < count * (A+B); j = next.fetch_add(1, std::memory_order_relaxed)) {
            const int b = j - count * A, row = (b % B) * Stage2;
            int e;
            while ((e = jobs[b/B].ready.load(std::memory_order_acquire)) < 0) _mm_pause();
            const uint16_t* w = bank + ids[e] * 3 * M + 2 * M;
            for (int i = row; i < row + Stage2; i += 4)
                dot4<I, false>(z + e * I, w + i * I, down + e * D + i);
        }
    }
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < D; j += 16) {
            __m512 sum = _mm512_setzero_ps();
            for (int k = t*K; k < (t+1)*K; ++k)
                sum = _mm512_fmadd_ps(_mm512_set1_ps(weights[k]),
                                      _mm512_loadu_ps(down + k * D + j), sum);
            _mm512_storeu_ps(y + t * D + j, sum);
        }
    }
    return 0;
}
