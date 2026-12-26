// E4M3FN weight-only GEMV. K and M are multiples of 128. Each [128,128]
// weight tile has one FP32 multiplier (the usual weight_scale_inv).
#include <immintrin.h>
#include <cpuid.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace {
using u8 = uint8_t;
using bf = uint16_t;
constexpr int B = 128, TILE = 4;

// All finite E4M3FN numbers are exactly representable as BF16. Keep a
// 256-byte positive map in four registers to handle subnormals and -0.
struct alignas(64) DecodeTable {
    bf mag[128];
    DecodeTable() {
        mag[0] = 0;
        for (int i=1; i<8; ++i) {
            int p = 31 - __builtin_clz(i);
            mag[i] = ((118 + p) << 7) | ((i - (1 << p)) << (7-p));
        }
        for (int i=8; i<127; ++i)
            mag[i] = (120 << 7) + (i << 4);
        mag[127] = 0x7fc0; // +/-0x7f are NaNs, not 480 in E4M3FN
    }
} lut;

inline __m512i expand32(const u8 *p) {
    __m512i x = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)p));
    __m512i lo = _mm512_permutex2var_epi16(_mm512_load_si512(lut.mag), x,
                                          _mm512_load_si512(lut.mag+32));
    __m512i hi = _mm512_permutex2var_epi16(_mm512_load_si512(lut.mag+64), x,
                                          _mm512_load_si512(lut.mag+96));
    __mmask32 upper = _mm512_test_epi16_mask(x, _mm512_set1_epi16(64));
    return _mm512_or_si512(_mm512_mask_blend_epi16(upper,lo,hi),
                            _mm512_and_si512(_mm512_slli_epi16(x,8),_mm512_set1_epi16(-32768)));
}
inline __m512 even(__m512i a) {return _mm512_castsi512_ps(_mm512_slli_epi32(a,16));}
inline __m512 odd(__m512i a) {return _mm512_castsi512_ps(_mm512_and_si512(a,_mm512_set1_epi32(-65536)));}
inline __m512 truncate_bf(__m512 a) { return odd(_mm512_castps_si512(a)); }
inline bf bf_rne(float x) {
    uint32_t v;
    std::memcpy(&v,&x,sizeof(v));
    return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}
bool native_supported() {
    unsigned a,b,c,d;
    return __get_cpuid_count(7,1,&a,&b,&c,&d) && (a & (1u<<5));
}

// Modes 0: pre-scale then truncate, 1: post-scale every 32 elements,
// 2: post-scale once per 128-element block. The fallback keeps packed BF16
// inputs but emulates the pairwise dot using two AVX-512 FP32 FMAs.
template<int mode>
void fma_tile(const u8 *w, const float *s, const bf *x, float *y, int k) {
    __m512 acc[TILE] = {};
    for (int b=0; b<k; b+=B) {
        __m512 tmp[TILE] = {};
        __m512 scale = _mm512_set1_ps(s[b/B]);
        #pragma GCC unroll 4
        for (int i=0; i<B; i+=32) {
            __m512i v = _mm512_loadu_si512(x+b+i);
            __m512 xe = even(v), xo = odd(v);
            #pragma GCC unroll 4
            for (int r=0; r<TILE; ++r) {
                __m512i wt = expand32(w+r*k+b+i);
                __m512 we = even(wt), wo = odd(wt);
                if constexpr (mode == 0) {
                    we = truncate_bf(_mm512_mul_ps(we,scale));
                    wo = truncate_bf(_mm512_mul_ps(wo,scale));
                    acc[r] = _mm512_fmadd_ps(we,xe,acc[r]);
                    acc[r] = _mm512_fmadd_ps(wo,xo,acc[r]);
                } else if constexpr (mode == 1) {
                    __m512 t = _mm512_fmadd_ps(we,xe,_mm512_mul_ps(wo,xo));
                    acc[r] = _mm512_fmadd_ps(t,scale,acc[r]);
                } else {
                    tmp[r] = _mm512_fmadd_ps(we,xe,tmp[r]);
                    tmp[r] = _mm512_fmadd_ps(wo,xo,tmp[r]);
                }
            }
        }
        if constexpr (mode == 2)
            for (int r=0; r<TILE; ++r) acc[r] = _mm512_fmadd_ps(tmp[r],scale,acc[r]);
    }
    for (int r=0; r<TILE; ++r) y[r] = _mm512_reduce_add_ps(acc[r]);
}

// Keep the BF16 extension confined to this function. Older Xeons take
// fma_tile instead, including during validation.
template<int mode>
__attribute__((target("avx512bf16")))
void native_tile(const u8 *w, const float *s, const bf *x, float *y, int k) {
    __m512 acc[TILE] = {};
    for (int b=0; b<k; b+=B) {
        __m512 tmp[TILE] = {};
        __m512 scale = _mm512_set1_ps(s[b/B]);
        #pragma GCC unroll 4
        for (int i=0; i<B; i+=32) {
            __m512bh v = (__m512bh)_mm512_loadu_si512(x+b+i);
            #pragma GCC unroll 4
            for (int r=0; r<TILE; ++r) {
                __m512i wt = expand32(w+r*k+b+i);
                if constexpr (mode == 0) {
                    __m512i we = _mm512_srli_epi32(_mm512_castps_si512(_mm512_mul_ps(even(wt),scale)),16);
                    __m512i wo = _mm512_castps_si512(truncate_bf(_mm512_mul_ps(odd(wt),scale)));
                    acc[r] = _mm512_dpbf16_ps(acc[r],(__m512bh)_mm512_or_si512(we,wo),v);
                } else if constexpr (mode == 1) {
                    __m512 t = _mm512_dpbf16_ps(_mm512_setzero_ps(),(__m512bh)wt,v);
                    acc[r] = _mm512_fmadd_ps(t,scale,acc[r]);
                } else {
                    tmp[r] = _mm512_dpbf16_ps(tmp[r],(__m512bh)wt,v);
                }
            }
        }
        if constexpr (mode == 2)
            for (int r=0; r<TILE; ++r) acc[r] = _mm512_fmadd_ps(tmp[r],scale,acc[r]);
    }
    for (int r=0; r<TILE; ++r) y[r] = _mm512_reduce_add_ps(acc[r]);
}
using Tile = void(*)(const u8*, const float*, const bf*, float*, int);
Tile choose(int mode) {
    static Tile native[3] = {native_tile<0>,native_tile<1>,native_tile<2>};
    static Tile fallback[3] = {fma_tile<0>,fma_tile<1>,fma_tile<2>};
    static const bool bf16 = native_supported();
    return bf16 ? native[mode] : fallback[mode];
}
struct alignas(64) Counter {std::atomic<int> n{0};};
}

extern "C" int has_dpbf16() {return native_supported();}
extern "C" void decode_all(const u8 *w, bf *out) {
    for (int i=0; i<256; i+=32) _mm512_storeu_si512(out+i,expand32(w+i));
}
extern "C" int gemv(const u8 *w,const float *s,const bf *x,float *y,
                    int m,int k,int mode,int nt) {
    if (m<=0 || k<=0 || m%B || k%B || mode<0 || mode>2 || nt<1) return -1;
    Tile tile = choose(mode);
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int r=0; r<m; r+=TILE)
        tile(w+size_t(r)*k,s+(r/B)*(k/B),x,y+r,k);
    return 0;
}

// Packed active experts [E, M, K] for gate/up, [E, K, M] for down.
// Each worker fuses gate/up, SiLU and BF16 conversion for its own rows.
// A worker team can start down as soon as its own expert is ready.
extern "C" int moe(const u8 *gate,const float *gs,const u8 *up,const float *us,
                   const u8 *down,const float *ds,const bf *x,const float *router,
                   bf *mid,float *partial,float *y,int e,int m,int k,int fine,int nt) {
    if (e<1 || e>64 || nt<e || m<=0 || k<=0 || m%B || k%B) return -1;
    Tile tile = choose(2);
    Counter ready[64];
    int actual=0;
    #pragma omp parallel num_threads(nt)
    {
        int t=omp_get_thread_num(), n=omp_get_num_threads();
        if (t==0) actual=n;
        if (n>=e) {
            int a=t*e/n, start=(a*n+e-1)/e, end=((a+1)*n+e-1)/e;
            int lane=t-start, team=end-start;
            size_t pos=size_t(a)*m*k, sp=pos/(B*B);
            int first=(m/TILE)*lane/team*TILE, last=(m/TILE)*(lane+1)/team*TILE;
            for (int r=first; r<last; r+=TILE) {
                size_t addr=pos+size_t(r)*k, sc=sp+(r/B)*(k/B);
                float g[TILE], u[TILE];
                tile(gate+addr,gs+sc,x,g,k);
                tile(up+addr,us+sc,x,u,k);
                for (int i=0;i<TILE;++i)
                    mid[a*m+r+i] = bf_rne(g[i]/(1.f+std::exp(-g[i]))*u[i]);
            }
            if (fine) {
                ready[a].n.fetch_add(1,std::memory_order_acq_rel);
                while (ready[a].n.load(std::memory_order_acquire)<team) _mm_pause();
            } else {
                #pragma omp barrier
            }
            first=(k/TILE)*lane/team*TILE;
            last=(k/TILE)*(lane+1)/team*TILE;
            for (int r=first; r<last; r+=TILE)
                tile(down+pos+size_t(r)*m,ds+sp+(r/B)*(m/B),mid+a*m,partial+a*k+r,m);
            #pragma omp barrier
            #pragma omp for schedule(static) nowait
            for (int r=0; r<k; ++r) {
                float sum=0;
                for (int i=0;i<e;++i) sum += router[i]*partial[i*k+r];
                y[r]=sum;
            }
        }
    }
    return actual>=e ? 0 : -2;
}

// DeepSeek-V2-Lite serving interface. Each row stores contiguous FP8
// gate, up and down weights followed by their three FP32 scale planes.
namespace {
constexpr int D=2048, H=1408, TOP=6, EXPERTS=64;
constexpr int MAT=H*D, SCALES=MAT/(B*B), STRIDE=3*MAT+3*SCALES*sizeof(float);
constexpr int CHUNK=64, FIRST=H/CHUNK, LAST=D/B;
static_assert(H%B==0 && D%B==0 && B%CHUNK==0 && STRIDE%64==0);

struct alignas(64) Job {
    std::atomic<int> left{FIRST}, ready{-1};
};
struct Scratch {
    std::unique_ptr<bf[]> inputs;
    std::unique_ptr<float[]> partial;
    std::unique_ptr<Job[]> jobs;
    int capacity=0;
    void allocate(int n) {
        if (n<=capacity) return;
        inputs.reset(new bf[n*(D+TOP*H)]);
        partial.reset(new float[n*TOP*D]);
        jobs.reset(new Job[n*TOP]);
        capacity=n;
    }
};
}

extern "C" int routed(const float *x,const int64_t *ids,const float *weights,
                      const u8 *bank,float *y,int n,int nt) {
    if (n<1 || n>4096 || nt<1 || nt>128) return 3;
    const int count=n*TOP;
    for (int i=0; i<count; ++i)
        if (ids[i]<0 || ids[i]>=EXPERTS) return 1;
    thread_local Scratch ws;
    try { ws.allocate(n); } catch (const std::bad_alloc&) { return 2; }
    auto *input=ws.inputs.get(), *mid=input+n*D;
    auto *partial=ws.partial.get();
    auto *tasks=ws.jobs.get();
    for (int i=0;i<count;++i) {
        tasks[i].left.store(FIRST,std::memory_order_relaxed);
        tasks[i].ready.store(-1,std::memory_order_relaxed);
    }
    for (int i=0;i<n*D;++i) input[i]=bf_rne(x[i]);
    Tile tile=choose(2);
    alignas(64) std::atomic<int> cursor{0};
    alignas(64) std::atomic<int> published{0};
    #pragma omp parallel num_threads(nt)
    {
        for (;;) {
            int task=cursor.fetch_add(1,std::memory_order_relaxed);
            if (task>=count*(FIRST+LAST)) break;
            if (task<count*FIRST) {
                int j=task/FIRST, row=(task%FIRST)*CHUNK;
                const u8 *w=bank+ids[j]*STRIDE;
                const float *s=reinterpret_cast<const float*>(w+3*MAT)+(row/B)*(D/B);
                const bf *v=input+(j/TOP)*D;
                for (int r=row; r<row+CHUNK; r+=TILE) {
                    float g[TILE], u[TILE];
                    tile(w+r*D,s,v,g,D);
                    tile(w+MAT+r*D,s+SCALES,v,u,D);
                    for (int i=0;i<TILE;++i)
                        mid[j*H+r+i]=bf_rne(g[i]/(1.f+std::exp(-g[i]))*u[i]);
                }
                // Publish this (token, expert) as soon as all its gate/up
                // rows have completed. Other experts need not have finished.
                if (tasks[j].left.fetch_sub(1,std::memory_order_acq_rel)==1) {
                    int idx=published.fetch_add(1,std::memory_order_relaxed);
                    tasks[idx].ready.store(j,std::memory_order_release);
                }
            } else {
                task-=count*FIRST;
                int row=(task%LAST)*B, j;
                while ((j=tasks[task/LAST].ready.load(std::memory_order_acquire))<0) _mm_pause();
                const u8 *w=bank+ids[j]*STRIDE;
                const float *s=reinterpret_cast<const float*>(w+3*MAT)+2*SCALES+(row/B)*(H/B);
                for (int r=row; r<row+B; r+=TILE)
                    tile(w+2*MAT+r*H,s,mid+j*H,partial+j*D+r,H);
            }
        }
    }
    for (int t=0;t<n;++t) {
        for (int r=0;r<D;r+=16) {
            __m512 sum=_mm512_setzero_ps();
            for (int j=t*TOP;j<(t+1)*TOP;++j) {
                __m512 p=_mm512_loadu_ps(partial+j*D+r);
                sum=_mm512_fmadd_ps(_mm512_set1_ps(weights[j]),p,sum);
            }
            _mm512_storeu_ps(y+t*D+r,sum);
        }
    }
    return 0;
}
