// =============================================================================
// Qwen3.5-9B decode engine v2 for sm_89 (RTX 40xx).
//
// Correctness reference: tools/v2/ref.py (matches Ollama greedy output).
// Weights: data/v2/weights.bin produced by tools/v2/convert_gguf.py ("W4G32":
// 4-bit q, group-32 uint8 scale/min, superblock-256 fp16 d/dmin; Q4_K exact).
//
// One decode step for B sequences ("slots") is a single CUDA graph:
//   embed+norm -> 32 x [in-proj GEMM -> (conv1d -> gated delta rule) | (qk-norm,
//   RoPE, KV write -> attention) -> out GEMM -> add+norm -> gate_up GEMM ->
//   SwiGLU -> down GEMM -> add+norm] -> LM head GEMM with fused argmax.
// Per-slot token ids and positions live in device memory, so the graph is
// captured once and reused for every step.
// =============================================================================
#include "qwen35_v2.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),       \
                    __FILE__, __LINE__);                                              \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

namespace {

constexpr int HID = 4096;
constexpr int NLAYER = 32;
constexpr int VOCAB = 248320;
constexpr int FFN = 12288;
constexpr int SSM_IN = 12352;   // qkv 8192 | z 4096 | beta 32 | alpha 32
constexpr int ATT_IN = 10240;   // q+gate 8192 (per head [q256|g256]) | k 1024 | v 1024
constexpr int CONV_CH = 8192;
constexpr int NSSM = 24;
constexpr int NATT = 8;
constexpr float EPS = 1e-6f;
constexpr int KV_PAGE = 16;  // tokens per KV-cache page
#ifndef KV_DEFAULT
#define KV_DEFAULT 2          // default KV cache format (0 bf16, 1 fp8, 2 int8), overridable with Q35_KV
#endif
#ifndef KV_G
#define KV_G 32               // 8-bit KV: dims per scale (32, 64, 128 or 256)
#endif
constexpr int KV_NG = 256 / KV_G;  // scales per (token, kv head)

inline bool is_attn(int l) { return (l + 1) % 4 == 0; }

// Packed weight matrix W[N][K] made of up to 4 row segments, each 4-bit (Q4_K), 5-bit (Q5_K) or 6-bit (Q6_K).
struct Mat {
    const uint4* qw;
    const uint4* sm;
    const uint4* dd;
    int N, K;
    int nseg = 1;
    int seg_end[4] = {0, 0, 0, 0};  // end tile (exclusive)
    int fmt[4] = {4, 4, 4, 4};
    const void* hp[4] = {nullptr, nullptr, nullptr, nullptr};
};

// -----------------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------------
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// (u & 0x000F000F) | 0x64006400  -> two fp16 values 1024+nibble (exact)
__device__ __forceinline__ uint32_t nib2h(uint32_t u) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(u), "r"(0x000F000Fu), "r"(0x64006400u));
    return r;
}

// fp16 x fp16 -> fp16 accumulate (full rate on GeForce Ada; used for 32-wide K partial sums only)
__device__ __forceinline__ void mma_f16(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// activations written for GEMM input: fp16, saturated (observed |x| < 400)
__device__ __forceinline__ __half to_act(float v) { return __float2half_rn(fminf(fmaxf(v, -60000.f), 60000.f)); }

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float2 h2f2(uint32_t u) {
    __half2 h = *reinterpret_cast<__half2*>(&u);
    return __half22float2(h);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < NT / 32; ++i) t += red[i];
    return t;
}

// -----------------------------------------------------------------------------
// W4G32 GEMM:  P[ks][m][n] = sum_{k in slice ks} X[m][k] * W[n][k]
// Block = 8 warps, each warp owns 32 output columns (one tile); blockIdx.y = K slice.
// MT = number of 16-row M tiles (Mp = 16*MT rows of X, row stride K).
// ARGMAX: instead of P, write per-(row, tile) argmax candidates (requires 1 slice).
// -----------------------------------------------------------------------------
// Main loop over K groups [g0, g1) of one 32-column tile, for one weight format.
template <int MT, int FMT>
__device__ __forceinline__ void tile_mainloop(float (&c)[MT][4][4], const __half* __restrict__ X, const Mat& W,
                                              int T, int seg_t0, const void* hpv, int g0, int g1, int lane) {
    const int K = W.K, G = K >> 5, SB = K >> 8;
    const int r = lane >> 2, q4 = lane & 3;
    const uint4* qw = W.qw + (size_t)T * G * 32 + lane;
    const uint2* sm = reinterpret_cast<const uint2*>(W.sm) + (size_t)T * G * 8 + r;
    const uint4* dd = W.dd + (size_t)T * SB * 8 + r;
    const uint32_t* hp5 = reinterpret_cast<const uint32_t*>(hpv) + (size_t)(T - seg_t0) * G * 32 + lane;
    const uint2* hp6 = reinterpret_cast<const uint2*>(hpv) + (size_t)(T - seg_t0) * G * 32 + lane;
    const __half* xr = X + (size_t)r * K + q4 * 8;
    const __half2 k1024 = __floats2half2_rn(1024.f, 1024.f);
    const int half_shift = 8 * (q4 >> 1);  // fmt 6: which 16-weight scale this lane uses

    for (int gb = g0; gb < g1; gb += 8) {
        const int sb = gb >> 3;
        const uint4 d4 = __ldg(dd + sb * 8);
        const uint32_t dw[4] = {d4.x, d4.y, d4.z, d4.w};
        float dv[4], mv[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f = h2f2(dw[t]);
            dv[t] = f.x;
            mv[t] = f.y;
        }
        #pragma unroll
        for (int h4 = 0; h4 < 8; h4 += 4) {
            uint4 wv[4];
            uint2 sv[4];
            uint2 hv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int g = gb + h4 + i;
                wv[i] = ld_stream(qw + (size_t)g * 32);
                sv[i] = __ldg(sm + (size_t)g * 8);
                if (FMT == 5) hv[i].x = __ldg(hp5 + (size_t)g * 32);
                if (FMT == 6) hv[i] = __ldg(hp6 + (size_t)g * 32);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int g = gb + h4 + i;
                uint4 xa[MT], xb[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    xa[m] = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)(m * 16) * K + g * 32));
                    xb[m] = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)(m * 16 + 8) * K + g * 32));
                }
                const uint32_t wt[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t sw = (t < 2 ? sv[i].x : sv[i].y) >> (16 * (t & 1));
                    float sf, of;
                    if (FMT == 6) {
                        sf = dv[t] * (float)(int8_t)((sw >> half_shift) & 0xFF);
                        of = -32.f * sf;
                    } else {
                        sf = dv[t] * (float)(sw & 0xFF);
                        of = -mv[t] * (float)((sw >> 8) & 0xFF);
                    }
                    const __half2 s2 = __floats2half2_rn(sf, sf);
                    const __half2 o2 = __floats2half2_rn(of, of);
                    uint32_t m4 = 0;
                    if (FMT == 5) {
                        const uint32_t e = (hv[i].x >> (8 * t)) & 0xFF;
                        m4 = ((e & 0x0F) | ((e & 0xF0) << 12)) << 4;
                    } else if (FMT == 6) {
                        const uint32_t w16 = ((t < 2 ? hv[i].x : hv[i].y) >> (16 * (t & 1))) & 0xFFFF;
                        m4 = ((w16 & 0xFF) | ((w16 & 0xFF00) << 8)) << 4;
                    }
                    const uint32_t u = wt[t];
                    uint32_t bb[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint32_t v = nib2h(u >> (4 * k));
                        if (FMT == 5) v |= (m4 >> k) & 0x00100010u;
                        if (FMT == 6) v |= (m4 >> (2 * k)) & 0x00300030u;
                        __half2 q = __hsub2(*reinterpret_cast<__half2*>(&v), k1024);
                        __half2 w = __hfma2(q, s2, o2);
                        bb[k] = *reinterpret_cast<uint32_t*>(&w);
                    }
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        uint32_t p[2] = {0u, 0u};
                        mma_f16(p, xa[m].x, xb[m].x, xa[m].y, xb[m].y, bb[0], bb[1]);
                        mma_f16(p, xa[m].z, xb[m].z, xa[m].w, xb[m].w, bb[2], bb[3]);
                        const float2 lo = h2f2(p[0]), hi = h2f2(p[1]);
                        c[m][t][0] += lo.x;
                        c[m][t][1] += lo.y;
                        c[m][t][2] += hi.x;
                        c[m][t][3] += hi.y;
                    }
                }
            }
        }
    }
}

// msplit: the M rows are split into msplit groups of MT*16 rows handled by adjacent blocks
// (blockIdx.x = tile_block * msplit + z), which read the same weights at about the same time (L2 hits).
template <int MT, bool ARGMAX>
__global__ void __launch_bounds__(256, (MT <= 2 ? 2 : 1)) k_gemm_w4g32(const __half* __restrict__ X, Mat W, int kchunk,
                                                   float* __restrict__ P, float2* __restrict__ cand, int msplit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int z = blockIdx.x % msplit;
    const int T = (blockIdx.x / msplit) * 8 + warp;
    X += (size_t)z * MT * 16 * W.K;
    const int N = W.N;
    if (T * 32 >= N) return;
    const int r = lane >> 2, q4 = lane & 3;
    const int g0 = (blockIdx.y * kchunk) >> 5, g1 = g0 + (kchunk >> 5);

    float c[MT][4][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int t = 0; t < 4; ++t)
            #pragma unroll
            for (int i = 0; i < 4; ++i) c[m][t][i] = 0.f;

    int sg = 0, st0 = 0;
    while (sg + 1 < W.nseg && T >= W.seg_end[sg]) { st0 = W.seg_end[sg]; ++sg; }
    const int fmt = W.fmt[sg];
    if (fmt == 4) tile_mainloop<MT, 4>(c, X, W, T, st0, W.hp[sg], g0, g1, lane);
    else if (fmt == 5) tile_mainloop<MT, 5>(c, X, W, T, st0, W.hp[sg], g0, g1, lane);
    else tile_mainloop<MT, 6>(c, X, W, T, st0, W.hp[sg], g0, g1, lane);

    if (!ARGMAX) {
        const int Mp = MT * 16 * msplit;
        float* Pk = P + (size_t)blockIdx.y * Mp * N;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int n0 = T * 32 + t * 8 + 2 * q4;
                const int row = z * MT * 16 + m * 16 + r;
                *reinterpret_cast<float2*>(Pk + (size_t)row * N + n0) = make_float2(c[m][t][0], c[m][t][1]);
                *reinterpret_cast<float2*>(Pk + (size_t)(row + 8) * N + n0) = make_float2(c[m][t][2], c[m][t][3]);
            }
    } else {
        const int ntile = N >> 5;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float best = -INFINITY;
                int bi = 0x7fffffff;
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float v = c[m][t][hf * 2 + e];
                        const int n = T * 32 + t * 8 + 2 * q4 + e;
                        if (v > best || (v == best && n < bi)) { best = v; bi = n; }
                    }
                #pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    const float ov = __shfl_xor_sync(0xffffffff, best, o);
                    const int oi = __shfl_xor_sync(0xffffffff, bi, o);
                    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
                }
                if (q4 == 0) {
                    const int row = z * MT * 16 + m * 16 + r + hf * 8;
                    cand[(size_t)row * ntile + T] = make_float2(best, __int_as_float(bi));
                }
            }
    }
}

__global__ void k_argmax(const float2* __restrict__ cand, int ncand, int* __restrict__ out,
                         const int* __restrict__ map = nullptr) {
    const int row = blockIdx.x;
    const float2* c = cand + (size_t)row * ncand;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < ncand; i += blockDim.x) {
        const float2 v = c[i];
        const int id = __float_as_int(v.y);
        if (v.x > best || (v.x == best && id < bi)) { best = v.x; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best, o);
        const int oi = __shfl_xor_sync(0xffffffff, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = sv[0];
        bi = si[0];
        for (int i = 1; i < (int)(blockDim.x >> 5); ++i)
            if (sv[i] > best || (sv[i] == best && si[i] < bi)) { best = sv[i]; bi = si[i]; }
        out[row] = map ? map[bi] : bi;
    }
}

// -----------------------------------------------------------------------------
// Sampling: temperature / top-k / top-p with exact Gumbel-max sampling.
// One block (1024 threads) per row; logits row r at logits + r * VOCAB.
// Parameters are per slot: slot = (pslot < 0 ? row : pslot).
// temp <= 0 -> greedy (argmax, lowest index on ties).
// Candidates with z = (l - max) / T < -26 carry < 1.2e-6 of the probability mass and are
// dropped when top-k / top-p filtering is active.
// -----------------------------------------------------------------------------
constexpr int SAMPLE_CAP = 32768;
constexpr float SAMPLE_ZMIN = -26.f;

__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
__device__ __forceinline__ float gumbel(unsigned long long seed, int pos, int i) {
    const unsigned long long h = mix64(seed ^ mix64(((unsigned long long)(unsigned)pos << 32) | (unsigned)i));
    const float u = ((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f);  // (0,1)
    return -__logf(-__logf(u));
}
__device__ __forceinline__ void amax_merge(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
}
// block-wide (value, index) argmax; result valid in all threads
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax_merge(v, i, __shfl_xor_sync(0xffffffff, v, o), __shfl_xor_sync(0xffffffff, i, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    v = sv[0]; i = si[0];
    for (int k = 1; k < (int)(blockDim.x >> 5); ++k) amax_merge(v, i, sv[k], si[k]);
}
__device__ float block_fsum(float v, float* sv) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sv[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < (int)(blockDim.x >> 5); ++k) t += sv[k];
    return t;
}

__global__ void __launch_bounds__(1024) k_sample(const float* __restrict__ logits, int row0,
                                                 const float* __restrict__ temp, const int* __restrict__ topk,
                                                 const float* __restrict__ topp,
                                                 const unsigned long long* __restrict__ seed,
                                                 const int* __restrict__ pos_arr, int pslot, int R,
                                                 float2* __restrict__ scratch, int* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ int s_cnt;
    const int r = row0 + blockIdx.x;
    const int slot = pslot < 0 ? r / R : pslot;
    const float* L = logits + (size_t)r * VOCAB;
    float mv = -INFINITY;
    int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) amax_merge(mv, mi, L[i], i);
    block_argmax(mv, mi, sv, si);
    const float T = temp[slot];
    if (!(T > 0.f)) {
        if (threadIdx.x == 0) out[r] = mi;
        return;
    }
    const float invT = 1.f / T;
    const int K = topk[slot];
    const float Pp = topp[slot];
    const bool useK = K > 0 && K < VOCAB, useP = Pp < 1.f;
    const unsigned long long sd = seed[slot];
    const int pos = pos_arr[r];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    if (!useK && !useP) {  // pure temperature sampling over the whole vocabulary
        for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
            amax_merge(bv, bi, (L[i] - mv) * invT + gumbel(sd, pos, i), i);
        block_argmax(bv, bi, sv, si);
        if (threadIdx.x == 0) out[r] = bi;
        return;
    }
    // total mass over z >= ZMIN, and candidate count at that cutoff
    float2* C = scratch + (size_t)blockIdx.x * SAMPLE_CAP;
    float zsum = 0.f, zc = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        const float z = (L[i] - mv) * invT;
        if (z >= SAMPLE_ZMIN) { zsum += __expf(z); zc += 1.f; }
    }
    const float Z = block_fsum(zsum, sv);
    float cut = SAMPLE_ZMIN;
    if (block_fsum(zc, sv) > (float)SAMPLE_CAP) {
        // too many candidates: raise the cutoff (smallest c with count(z >= c) <= CAP)
        float lo = SAMPLE_ZMIN, hi = 1e-6f;
        for (int it = 0; it < 20; ++it) {
            const float m = 0.5f * (lo + hi);
            float c = 0.f;
            for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) c += ((L[i] - mv) * invT >= m) ? 1.f : 0.f;
            if (block_fsum(c, sv) <= (float)SAMPLE_CAP) hi = m; else lo = m;
        }
        cut = hi;
    }
    if (threadIdx.x == 0) s_cnt = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        const float z = (L[i] - mv) * invT;
        if (z >= cut) {
            const int j = atomicAdd(&s_cnt, 1);
            if (j < SAMPLE_CAP) C[j] = make_float2(z, __int_as_float(i));
        }
    }
    __syncthreads();
    const int n = min(s_cnt, SAMPLE_CAP);
    // bisection for thresholds: tau_p = largest t with mass(z >= t) >= p * Z ; tau_k = smallest t with count <= K
    float plo = cut, phi = 0.f, klo = cut, khi = 1e-6f;
    bool kdone = !useK;
    if (useK) {  // if all candidates fit in K, no k-filtering is needed
        int c = 0;
        for (int j = threadIdx.x; j < n; j += blockDim.x) c += 1;
        c = (int)block_fsum((float)c, sv);
        if (c <= K) kdone = true;
    }
    for (int it = 0; it < 30; ++it) {
        const float pm = 0.5f * (plo + phi), km = 0.5f * (klo + khi);
        float ms = 0.f, cn = 0.f;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const float z = C[j].x;
            if (useP && z >= pm) ms += __expf(z);
            if (!kdone && z >= km) cn += 1.f;
        }
        if (useP) {
            ms = block_fsum(ms, sv);
            if (ms >= Pp * Z) plo = pm; else phi = pm;
        }
        if (!kdone) {
            cn = block_fsum(cn, sv);
            if (cn <= (float)K) khi = km; else klo = km;
        }
    }
    float tau = -INFINITY;
    if (useP) tau = fmaxf(tau, plo);
    if (!kdone) tau = fmaxf(tau, khi);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float2 c = C[j];
        const int id = __float_as_int(c.y);
        if (c.x >= tau) amax_merge(bv, bi, c.x + gumbel(sd, pos, id), id);
    }
    block_argmax(bv, bi, sv, si);
    if (threadIdx.x == 0) out[r] = (bi == 0x7fffffff) ? mi : bi;
}

__device__ __forceinline__ float sum_slices(const float* __restrict__ P, int ks, size_t stride, size_t idx) {
    float v = 0.f;
    for (int s = 0; s < ks; ++s) v += P[s * stride + idx];
    return v;
}

// -----------------------------------------------------------------------------
// Embedding lookup (zero-copy host table) + RMSNorm -> residual (fp32) and X (bf16)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_embed_norm(const __nv_bfloat16* __restrict__ emb, const int* __restrict__ tok,
                                                    const float* __restrict__ w, float* __restrict__ xres,
                                                    __half* __restrict__ X) {
    __shared__ float red[8];
    const int b = blockIdx.x;
    const __nv_bfloat16* e = emb + (size_t)tok[b] * HID;
    float v[16];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int base = (threadIdx.x + i * 256) * 8;
        const uint4 u = *reinterpret_cast<const uint4*>(e + base);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            v[i * 8 + 2 * j] = f.x;
            v[i * 8 + 2 * j + 1] = f.y;
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += v[i] * v[i];
    const float rr = rsqrtf(block_sum<256>(ss, red) / HID + EPS);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int base = (threadIdx.x + i * 256) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            xres[(size_t)b * HID + base + j] = v[i * 8 + j];
            X[(size_t)b * HID + base + j] = to_act(v[i * 8 + j] * rr * w[base + j]);
        }
    }
}

// x += sum_ks P ; X = bf16(rmsnorm(x) * w)
__global__ void __launch_bounds__(256) k_add_norm(float* __restrict__ xres, const float* __restrict__ P, int ks,
                                                  size_t pstride, const float* __restrict__ w,
                                                  __half* __restrict__ X) {
    __shared__ float red[8];
    const int b = blockIdx.x;
    float v[16];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = threadIdx.x + i * 256;
        const size_t idx = (size_t)b * HID + c;
        float x = xres[idx];
        if (P) x += sum_slices(P, ks, pstride, idx);
        v[i] = x;
        ss += x * x;
    }
    const float rr = rsqrtf(block_sum<256>(ss, red) / HID + EPS);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = threadIdx.x + i * 256;
        const size_t idx = (size_t)b * HID + c;
        xres[idx] = v[i];
        X[idx] = to_act(v[i] * rr * w[c]);
    }
}

constexpr int PRE_ROWS_FA = 64;  // prefill chunk rows (= PRE_ROWS)
constexpr int DROW = 260;  // per (row, layer, head) speculative row record: k[128] v[128] decay beta

// One gated-delta-rule state update from a saved row record (same arithmetic as k_ssm_delta), 128 threads.
__device__ __forceinline__ void delta_replay_row(uint4 (&Sv)[16], const float* __restrict__ rb, float* sk, float* sv,
                                                 float* sdelta, float (*sred)[129], int tid, int i0, int j0, int ig) {
    sk[tid] = rb[tid];
    sv[tid] = rb[128 + tid];
    const float decay = rb[256], beta = rb[257];
    __syncthreads();
    float acc_[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) {
        const float ki = sk[i0 + ii];
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&Sv[ii]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = h2f2(u[e]);
            acc_[2 * e] += f.x * ki;
            acc_[2 * e + 1] += f.y * ki;
        }
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) sred[ig][j0 + e] = acc_[e];
    __syncthreads();
    {
        float t = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) t += sred[k][tid];
        sdelta[tid] = (sv[tid] - decay * t) * beta;
    }
    __syncthreads();
    float dl[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) dl[e] = sdelta[j0 + e];
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) {
        const float ki = sk[i0 + ii];
        uint32_t* u = reinterpret_cast<uint32_t*>(&Sv[ii]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float2 f = h2f2(u[e]);
            f.x = fmaf(decay, f.x, ki * dl[2 * e]);
            f.y = fmaf(decay, f.y, ki * dl[2 * e + 1]);
            __half2 hh = __float22half2_rn(f);
            u[e] = *reinterpret_cast<uint32_t*>(&hh);
        }
    }
    __syncthreads();
}

// Lazy speculative commit: pend[slot] = rows of the last verify pass still to be applied to the recurrent state
// (accepted drafts + 1), stored at rows slot * (*rprev) + i of the row buffers.
struct Pending {
    const int* pend;       // [B] or nullptr
    const int* rprev;      // device scalar
    const float* drow;     // this layer's delta row records, row stride NSSM * 32 * DROW
    const float* craw;     // this layer's conv raw inputs, row stride NSSM * CONV_CH
};

// -----------------------------------------------------------------------------
// Gated DeltaNet: causal depthwise conv1d (k=4) + SiLU, conv state shift
// -----------------------------------------------------------------------------
// Decode (pslot < 0): grid.y = B, row b belongs to slot b.
// Prefill (pslot >= 0): grid.y = 1, rows 0..nrows-1 are consecutive tokens of slot pslot.
__global__ void __launch_bounds__(256) k_ssm_conv(const float* __restrict__ P, int ks, size_t pstride,
                                                  const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                                  size_t cs_bstride, float* __restrict__ conv_out, int pslot,
                                                  int nrows, int R, float* __restrict__ rawbuf, size_t raw_stride,
                                                  Pending pd) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int slot = pslot < 0 ? blockIdx.y : pslot;
    const int r0 = pslot < 0 ? blockIdx.y * R : 0;
    const int nr = pslot < 0 ? R : nrows;
    float* st = conv_state + (size_t)slot * cs_bstride;
    float s0 = st[c], s1 = st[CONV_CH + c], s2 = st[2 * CONV_CH + c];
    const int nrep = pd.pend ? pd.pend[slot] : 0;
    if (nrep) {
        const int rp = *pd.rprev;
        for (int i = 0; i < nrep; ++i) {
            s0 = s1;
            s1 = s2;
            s2 = pd.craw[(size_t)(slot * rp + i) * raw_stride + c];
        }
        if (rawbuf) {  // verify pass: persist the committed state now (this pass's rows stay uncommitted)
            st[c] = s0;
            st[CONV_CH + c] = s1;
            st[2 * CONV_CH + c] = s2;
        }
    }
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    for (int r = r0; r < r0 + nr; ++r) {
        const float raw = sum_slices(P, ks, pstride, (size_t)r * SSM_IN + c);
        const float y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * raw;
        conv_out[(size_t)r * CONV_CH + c] = silu(y);
        s0 = s1;
        s1 = s2;
        s2 = raw;
        if (rawbuf) rawbuf[(size_t)r * raw_stride + c] = raw;  // speculative verify: state is committed later
    }
    if (rawbuf) return;
    st[c] = s0;
    st[CONV_CH + c] = s1;
    st[2 * CONV_CH + c] = s2;
}

// -----------------------------------------------------------------------------
// Gated delta rule (one token) + gated RMSNorm.  Grid (32 v-heads, B), 128 threads.
// State S[i=k][j=v] fp16, thread (ig = tid/16, jg = tid%16) owns rows i0..i0+15, cols j0..j0+7.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_ssm_delta(const float* __restrict__ conv_out, const float* __restrict__ P,
                                                   int ks, size_t pstride, const float* __restrict__ ssm_a,
                                                   const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
                                                   __half* __restrict__ state, size_t st_bstride,
                                                   __half* __restrict__ X, int pslot, int nrows, int R,
                                                   float* __restrict__ rowbuf, size_t row_stride, Pending pd) {
    __shared__ float sq[128], sk[128], sv[128], sdelta[128];
    __shared__ float sred[8][129];
    __shared__ float red[4];
    __shared__ float s_decay, s_beta;
    const int h = blockIdx.x, tid = threadIdx.x;
    const int slot = pslot < 0 ? blockIdx.y : pslot;
    const int r0 = pslot < 0 ? blockIdx.y * R : 0;
    const int nr = pslot < 0 ? R : nrows;
    const int kh = h & 15;  // GGUF stores v heads tiled over k heads
    const int jg = tid & 15, ig = tid >> 4;
    const int j0 = jg * 8, i0 = ig * 16;
    __half* S = state + (size_t)slot * st_bstride + (size_t)h * 16384;
    uint4 Sv[16];
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) Sv[ii] = *reinterpret_cast<const uint4*>(S + (size_t)(i0 + ii) * 128 + j0);
    {
        const int nrep = pd.pend ? pd.pend[slot] : 0;
        if (nrep) {
            const int rp = *pd.rprev;
            for (int i = 0; i < nrep; ++i)
                delta_replay_row(Sv, pd.drow + (size_t)(slot * rp + i) * row_stride + (size_t)h * DROW, sk, sv,
                                 sdelta, sred, tid, i0, j0, ig);
            if (rowbuf) {
                #pragma unroll
                for (int ii = 0; ii < 16; ++ii) *reinterpret_cast<uint4*>(S + (size_t)(i0 + ii) * 128 + j0) = Sv[ii];
            }
        }
    }

    for (int b = r0; b < r0 + nr; ++b) {
        const float* co = conv_out + (size_t)b * CONV_CH;
        const float qv = co[kh * 128 + tid];
        const float kv = co[2048 + kh * 128 + tid];
        sv[tid] = co[4096 + h * 128 + tid];
        const float qn = block_sum<128>(qv * qv, red);
        const float kn = block_sum<128>(kv * kv, red);
        sq[tid] = qv * rsqrtf(qn + 1e-6f) * 0.08838834764831845f;  // / sqrt(128)
        sk[tid] = kv * rsqrtf(kn + 1e-6f);
        if (tid == 0) {
            const float a = sum_slices(P, ks, pstride, (size_t)b * SSM_IN + 12320 + h);
            const float bb = sum_slices(P, ks, pstride, (size_t)b * SSM_IN + 12288 + h);
            const float x = a + dt_bias[h];
            const float sp = (x > 20.f) ? x : log1pf(expf(x));
            s_decay = expf(ssm_a[h] * sp);
            s_beta = 1.f / (1.f + expf(-bb));
        }
        __syncthreads();
        const float decay = s_decay, beta = s_beta;
        if (rowbuf) {  // speculative verify: keep this row's inputs; the state is committed by k_spec_commit
            float* rb = rowbuf + (size_t)b * row_stride + (size_t)h * DROW;
            rb[tid] = sk[tid];
            rb[128 + tid] = sv[tid];
            if (tid == 0) { rb[256] = decay; rb[257] = beta; }
        }

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ii = 0; ii < 16; ++ii) {
            const float ki = sk[i0 + ii];
            const uint32_t* u = reinterpret_cast<const uint32_t*>(&Sv[ii]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = h2f2(u[e]);
                acc[2 * e] += f.x * ki;
                acc[2 * e + 1] += f.y * ki;
            }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) sred[ig][j0 + e] = acc[e];
        __syncthreads();
        {
            float t = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) t += sred[i][tid];
            sdelta[tid] = (sv[tid] - decay * t) * beta;
        }
        __syncthreads();
        float dl[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) { dl[e] = sdelta[j0 + e]; acc[e] = 0.f; }
        #pragma unroll
        for (int ii = 0; ii < 16; ++ii) {
            const float ki = sk[i0 + ii], qi = sq[i0 + ii];
            uint32_t* u = reinterpret_cast<uint32_t*>(&Sv[ii]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 f = h2f2(u[e]);
                f.x = fmaf(decay, f.x, ki * dl[2 * e]);
                f.y = fmaf(decay, f.y, ki * dl[2 * e + 1]);
                acc[2 * e] += f.x * qi;
                acc[2 * e + 1] += f.y * qi;
                __half2 hh = __float22half2_rn(f);
                u[e] = *reinterpret_cast<uint32_t*>(&hh);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < 8; ++e) sred[ig][j0 + e] = acc[e];
        __syncthreads();
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o += sred[i][tid];
        const float on = block_sum<128>(o * o, red);
        const float z = sum_slices(P, ks, pstride, (size_t)b * SSM_IN + 8192 + h * 128 + tid);
        const float y = o * rsqrtf(on / 128.f + EPS) * norm_w[tid] * silu(z);
        X[(size_t)b * HID + h * 128 + tid] = to_act(y);
        __syncthreads();
    }
    if (rowbuf) return;
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) *reinterpret_cast<uint4*>(S + (size_t)(i0 + ii) * 128 + j0) = Sv[ii];
}

// -----------------------------------------------------------------------------
// Attention prep: q/k RMSNorm, partial RoPE (64 dims, rotate-half), KV-cache write.
// Grid (24, B): heads 0..15 = q, 16..19 = k, 20..23 = v.  256 threads (one per dim).
// KV cache is paged: token pos of slot s lives at page tbl[s * maxp + pos / 16], row pos % 16;
// per layer layout [page * 16 + row][4 kv heads][256].
// -----------------------------------------------------------------------------
// KV cache formats: 0 = bf16, 1 = fp8 e4m3, 2 = int8; 8-bit formats keep one fp16 scale per KV_G dims of each
// (token, kv head) (absmax / 448 resp. / 127), stored in ksc/vsc [page * 16 + row][4][KV_NG].
enum { KV_BF16 = 0, KV_FP8 = 1, KV_INT8 = 2 };

template <int KVF>
__device__ __forceinline__ void kv_store(void* base, __half* sc, size_t prow, int head, int d, float v, float* red) {
    if (KVF == KV_BF16) {
        reinterpret_cast<__nv_bfloat16*>(base)[(prow * 4 + head) * 256 + d] = __float2bfloat16(v);
        return;
    }
    float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (KV_G > 32) {
        __syncthreads();
        if ((d & 31) == 0) red[d >> 5] = m;
        __syncthreads();
        const int w0 = (d / KV_G) * (KV_G / 32);
        m = red[w0];
        #pragma unroll
        for (int i = 1; i < KV_G / 32; ++i) m = fmaxf(m, red[w0 + i]);
    }
    const float qmax = KVF == KV_FP8 ? 448.f : 127.f;
    __half sh = __float2half_ru(m / qmax);                 // round up: |v / scale| <= qmax
    if (!(__half2float(sh) > 0.f)) sh = __float2half(1.f);  // all-zero group (or underflow)
    const float scale = __half2float(sh);
    uint8_t q;
    if (KVF == KV_FP8) q = (uint8_t)__nv_cvt_float_to_fp8(v / scale, __NV_SATFINITE, __NV_E4M3);
    else q = (uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v / scale)));
    reinterpret_cast<uint8_t*>(base)[(prow * 4 + head) * 256 + d] = q;
    if (d % KV_G == 0) sc[(prow * 4 + head) * KV_NG + d / KV_G] = sh;
}

template <int KVF>
__global__ void __launch_bounds__(256) k_attn_prep(const float* __restrict__ P, int ks, size_t pstride,
                                                   const float* __restrict__ qnw, const float* __restrict__ knw,
                                                   const int* __restrict__ pos_arr, const int* __restrict__ tbl,
                                                   int maxp, float* __restrict__ qbuf,
                                                   void* __restrict__ kc, void* __restrict__ vc,
                                                   __half* __restrict__ ksc, __half* __restrict__ vsc,
                                                   int pslot, int R) {
    __shared__ float red[8];
    __shared__ float sx[256];
    const int hd = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int slot = pslot < 0 ? b / R : pslot;
    const int pos = pos_arr[b];
    if (pos < 0) return;  // padding row
    const size_t prow = (size_t)tbl[slot * maxp + pos / KV_PAGE] * KV_PAGE + pos % KV_PAGE;
    size_t col;
    if (hd < 16) col = hd * 512 + d;
    else if (hd < 20) col = 8192 + (hd - 16) * 256 + d;
    else col = 9216 + (hd - 20) * 256 + d;
    float v = sum_slices(P, ks, pstride, (size_t)b * ATT_IN + col);
    if (hd >= 20) {
        kv_store<KVF>(vc, vsc, prow, hd - 20, d, v, red);
        return;
    }
    const float ss = block_sum<256>(v * v, red);
    v = v * rsqrtf(ss / 256.f + EPS) * (hd < 16 ? qnw[d] : knw[d]);
    sx[d] = v;
    __syncthreads();
    if (d < 64) {
        const int i = d & 31;
        const float inv = powf(10000000.0f, -(float)(2 * i) / 64.0f);
        float sn, cs;
        sincosf((float)pos * inv, &sn, &cs);
        v = (d < 32) ? (v * cs - sx[d + 32] * sn) : (v * cs + sx[d - 32] * sn);
    }
    if (hd < 16) qbuf[((size_t)b * 16 + hd) * 256 + d] = v;
    else kv_store<KVF>(kc, ksc, prow, hd - 16, d, v, red);
}

// -----------------------------------------------------------------------------
// Decode attention for one kv head (4 q heads) of one slot.  Grid (4, B), 256 threads.
// Each warp handles tokens t = warp, warp+8, ...; lane owns 8 of the 256 dims.
// -----------------------------------------------------------------------------
// 8 raw (unscaled) values of one cache row segment -> float
template <int KVF>
__device__ __forceinline__ void kv_unpack8(const uint4& u, float (&f)[8]) {
    if (KVF == KV_BF16) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = __bfloat1622float2(p[j]);
            f[2 * j] = a.x;
            f[2 * j + 1] = a.y;
        }
    } else if (KVF == KV_FP8) {
        const uint32_t w[2] = {u.x, u.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_fp8x2_storage_t pr = (__nv_fp8x2_storage_t)((w[j >> 1] >> (16 * (j & 1))) & 0xFFFF);
            const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(pr, __NV_E4M3);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&hr));
            f[2 * j] = a.x;
            f[2 * j + 1] = a.y;
        }
    } else {
        const uint32_t w[2] = {u.x, u.y};
        #pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = (float)(int8_t)((w[j >> 2] >> (8 * (j & 3))) & 0xFF);
    }
}

template <int KVF>
__device__ __forceinline__ uint4 kv_load8(const void* base, size_t elem) {
    if (KVF == KV_BF16) return *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(base) + elem);
    const uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(base) + elem);
    return make_uint4(v.x, v.y, 0u, 0u);
}

constexpr int DEC_SPLIT = 16;     // max key splits of a decode row
constexpr int DEC_SPLIT_TOK = 1024;  // one split per this many keys
constexpr int DEC_ROWS = 64;      // max rows of a decode attention launch
__device__ __forceinline__ int dec_nsplit(int L) { return min(DEC_SPLIT, (L + DEC_SPLIT_TOK - 1) / DEC_SPLIT_TOK); }

template <int KVF>
__global__ void __launch_bounds__(256) k_attn_decode(const float* __restrict__ qbuf,
                                                     const void* __restrict__ kc, const void* __restrict__ vc,
                                                     const __half* __restrict__ ksc, const __half* __restrict__ vsc,
                                                     const int* __restrict__ pos_arr, const int* __restrict__ tbl,
                                                     int maxp, const float* __restrict__ P, int ks, size_t pstride,
                                                     __half* __restrict__ X, int pslot, int R,
                                                     float* __restrict__ Opart, float2* __restrict__ MLpart) {
    __shared__ float s_m[8][4], s_l[8][4];
    __shared__ float s_acc[8][4][256];
    const int kvh = blockIdx.x, b = blockIdx.y;
    const int slot = pslot < 0 ? b / R : pslot;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int L = pos_arr[b] + 1;
    if (L <= 0) {  // padding row
        if (blockIdx.z == 0)
            for (int i = threadIdx.x; i < 1024; i += 256) X[(size_t)b * HID + kvh * 1024 + i] = __float2half(0.f);
        return;
    }
    // long rows are split over keys (flash decoding); the split count depends only on the row's length
    const int nsp = dec_nsplit(L), z = blockIdx.z;
    if (z >= nsp) return;
    const int chunk = ((L + nsp - 1) / nsp + 31) & ~31;
    const int tb = z * chunk, te = min(L, tb + chunk);
    float q[4][8];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            q[hh][e] = qbuf[((size_t)b * 16 + kvh * 4 + hh) * 256 + lane * 8 + e] * 0.0625f;
    float m[4], l[4], acc[4][8];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[hh][e] = 0.f;
    }
    const size_t eoff = (size_t)kvh * 256 + lane * 8;
    const int* st = tbl + slot * maxp;
    constexpr int U = 4;  // tokens per warp iteration (loads issued together for memory parallelism)
    for (int t0 = tb + warp; t0 < te; t0 += 8 * U) {
        uint4 ku[U], vu[U];
        float kscl[U], vscl[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int t = t0 + 8 * u;
            kscl[u] = vscl[u] = 1.f;
            if (t < te) {
                const size_t prow = (size_t)__ldg(st + t / KV_PAGE) * KV_PAGE + t % KV_PAGE;
                ku[u] = kv_load8<KVF>(kc, prow * 1024 + eoff);
                vu[u] = kv_load8<KVF>(vc, prow * 1024 + eoff);
                if (KVF != KV_BF16) {
                    const size_t si = (prow * 4 + kvh) * KV_NG + lane * 8 / KV_G;
                    kscl[u] = __half2float(ksc[si]);
                    vscl[u] = __half2float(vsc[si]);
                }
            }
        }
        float s[U][4];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            float kf[8];
            kv_unpack8<KVF>(ku[u], kf);
            #pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                float d = 0.f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) d += q[hh][e] * kf[e];
                s[u][hh] = d * kscl[u];  // per-lane group scale, applied before the cross-lane sum
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            #pragma unroll
            for (int u = 0; u < U; ++u)
                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) s[u][hh] += __shfl_xor_sync(0xffffffff, s[u][hh], o);
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            if (t0 + 8 * u >= te) break;
            float vf[8];
            kv_unpack8<KVF>(vu[u], vf);
            #pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const float sc = s[u][hh];
                const float mn = fmaxf(m[hh], sc);
                const float corr = __expf(m[hh] - mn);
                const float pr = __expf(sc - mn);
                l[hh] = l[hh] * corr + pr;
                const float pv = pr * vscl[u];
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[hh][e] = acc[hh][e] * corr + pv * vf[e];
                m[hh] = mn;
            }
        }
    }
    if (lane == 0)
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) { s_m[warp][hh] = m[hh]; s_l[warp][hh] = l[hh]; }
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        #pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[warp][hh][lane * 8 + e] = acc[hh][e];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = threadIdx.x + k * 256;
        const int hh = idx >> 8, d = idx & 255;
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w][hh]);
        float Ls = 0.f, o = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = (s_l[w][hh] > 0.f) ? expf(s_m[w][hh] - M) : 0.f;
            Ls += s_l[w][hh] * f;
            o += s_acc[w][hh][d] * f;
        }
        const int h = kvh * 4 + hh;
        if (nsp > 1) {  // partial: merged by k_attn_dcombine
            Opart[(((size_t)z * DEC_ROWS + b) * 16 + h) * 256 + d] = o;
            if (d == 0) MLpart[((size_t)z * DEC_ROWS + b) * 16 + h] = make_float2(M, Ls);
            continue;
        }
        const float gate = sum_slices(P, ks, pstride, (size_t)b * ATT_IN + h * 512 + 256 + d);
        X[(size_t)b * HID + h * 256 + d] = to_act((o / Ls) / (1.f + expf(-gate)));
    }
}

// Merge the key splits of long decode rows.  Grid (16 heads, nrows), 256 threads.
__global__ void __launch_bounds__(256) k_attn_dcombine(const float* __restrict__ Opart,
                                                       const float2* __restrict__ MLpart,
                                                       const int* __restrict__ pos_arr, const float* __restrict__ P,
                                                       int ks, size_t pstride, __half* __restrict__ X) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int L = pos_arr[b] + 1;
    if (L <= 0) return;
    const int nsp = dec_nsplit(L);
    if (nsp <= 1) return;
    float M = -INFINITY;
    for (int z = 0; z < nsp; ++z) M = fmaxf(M, MLpart[((size_t)z * DEC_ROWS + b) * 16 + h].x);
    float Ls = 0.f, o = 0.f;
    for (int z = 0; z < nsp; ++z) {
        const float2 ml = MLpart[((size_t)z * DEC_ROWS + b) * 16 + h];
        if (!(ml.y > 0.f)) continue;
        const float f = __expf(ml.x - M);
        Ls += ml.y * f;
        o += Opart[(((size_t)z * DEC_ROWS + b) * 16 + h) * 256 + d] * f;
    }
    const float gate = sum_slices(P, ks, pstride, (size_t)b * ATT_IN + h * 512 + 256 + d);
    X[(size_t)b * HID + h * 256 + d] = to_act((o / Ls) / (1.f + expf(-gate)));
}

// -----------------------------------------------------------------------------
// Prefill attention (flash style, tensor cores).  One block = one q head x 64 query rows of one slot x one key
// split; 4 warps x 16 rows.  K/V tiles of 64 keys are dequantized to fp16 in shared memory (V transposed).
// Partial (m, l, O) per split go to Opart; k_fa_combine merges splits and applies the output gate.
// -----------------------------------------------------------------------------
constexpr int FA_KT = 64;          // keys per tile
constexpr int FA_KS = 256 + 8;     // Ks row stride (halfs)
constexpr int FA_VS = FA_KT + 8;   // Vt row stride (halfs)
constexpr int FA_SPLIT = 8;        // max key splits
constexpr size_t FA_SMEM = (size_t)(FA_KT * FA_KS + 256 * FA_VS) * 2;

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

template <int KVF>
__global__ void __launch_bounds__(128, 1) k_fa_prefill(const float* __restrict__ qbuf, const void* __restrict__ kc,
                                                       const void* __restrict__ vc, const __half* __restrict__ ksc,
                                                       const __half* __restrict__ vsc, const int* __restrict__ pos_arr,
                                                       const int* __restrict__ tbl, int maxp, int slot, int nrows,
                                                       int L, int tiles_per_split, float* __restrict__ Opart,
                                                       float2* __restrict__ MLpart) {
    extern __shared__ __half fa_sm[];
    __half* Ks = fa_sm;                     // [64][FA_KS]
    __half* Vt = fa_sm + FA_KT * FA_KS;     // [256][FA_VS]
    const int h = blockIdx.x, z = blockIdx.y, kvh = h >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int r0 = warp * 16 + g, r1 = r0 + 8;  // this thread's two query rows
    const int p0 = r0 < nrows ? pos_arr[r0] : -1, p1 = r1 < nrows ? pos_arr[r1] : -1;
    // Q fragments (scaled by 1/sqrt(256) = 1/16, exact in fp16)
    uint32_t qa[16][4];
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const int c = ks * 16 + 2 * tig;
        auto qv = [&](int r, int cc) -> float {
            return r < nrows ? qbuf[((size_t)r * 16 + h) * 256 + cc] * 0.0625f : 0.f;
        };
        qa[ks][0] = pack_h2(qv(r0, c), qv(r0, c + 1));
        qa[ks][1] = pack_h2(qv(r1, c), qv(r1, c + 1));
        qa[ks][2] = pack_h2(qv(r0, c + 8), qv(r0, c + 9));
        qa[ks][3] = pack_h2(qv(r1, c + 8), qv(r1, c + 9));
    }
    float o[32][4];
    #pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int ntiles = (L + FA_KT - 1) / FA_KT;
    const int t_begin = z * tiles_per_split, t_end = min(ntiles, t_begin + tiles_per_split);
    const int* st = tbl + slot * maxp;
    for (int t = t_begin; t < t_end; ++t) {
        __syncthreads();
        {   // load + dequantize: thread -> (key = tid / 2, dims half = tid % 2 -> 128 dims)
            const int key = tid >> 1, d0 = (tid & 1) * 128, kp = t * FA_KT + key;
            if (kp < L) {
                const size_t prow = (size_t)__ldg(st + kp / KV_PAGE) * KV_PAGE + kp % KV_PAGE;
                const size_t e0 = (prow * 4 + kvh) * 256 + d0;
                #pragma unroll 4
                for (int c = 0; c < 128; c += 8) {
                    float kf[8], vf[8];
                    kv_unpack8<KVF>(kv_load8<KVF>(kc, e0 + c), kf);
                    kv_unpack8<KVF>(kv_load8<KVF>(vc, e0 + c), vf);
                    float ksl = 1.f, vsl = 1.f;
                    if (KVF != KV_BF16) {
                        const size_t si = (prow * 4 + kvh) * KV_NG + (d0 + c) / KV_G;
                        ksl = __half2float(ksc[si]);
                        vsl = __half2float(vsc[si]);
                    }
                    uint4 kk;
                    kk.x = pack_h2(kf[0] * ksl, kf[1] * ksl);
                    kk.y = pack_h2(kf[2] * ksl, kf[3] * ksl);
                    kk.z = pack_h2(kf[4] * ksl, kf[5] * ksl);
                    kk.w = pack_h2(kf[6] * ksl, kf[7] * ksl);
                    *reinterpret_cast<uint4*>(Ks + key * FA_KS + d0 + c) = kk;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) Vt[(d0 + c + e) * FA_VS + key] = __float2half(vf[e] * vsl);
                }
            } else {
                for (int c = 0; c < 128; c += 8) *reinterpret_cast<uint4*>(Ks + key * FA_KS + d0 + c) = make_uint4(0, 0, 0, 0);
                for (int e = 0; e < 128; ++e) Vt[(d0 + e) * FA_VS + key] = __float2half(0.f);
            }
        }
        __syncthreads();
        // S = Q K^T for 16 rows x 64 keys
        float sacc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0.f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half* kr = Ks + (j * 8 + g) * FA_KS + ks * 16 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+f"(sacc[j][0]), "+f"(sacc[j][1]), "+f"(sacc[j][2]), "+f"(sacc[j][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
            }
        }
        // causal mask + online softmax
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k0 = t * FA_KT + j * 8 + 2 * tig;
            if (k0 > p0) sacc[j][0] = -INFINITY;
            if (k0 + 1 > p0) sacc[j][1] = -INFINITY;
            if (k0 > p1) sacc[j][2] = -INFINITY;
            if (k0 + 1 > p1) sacc[j][3] = -INFINITY;
            mx0 = fmaxf(mx0, fmaxf(sacc[j][0], sacc[j][1]));
            mx1 = fmaxf(mx1, fmaxf(sacc[j][2], sacc[j][3]));
        }
        #pragma unroll
        for (int o_ = 1; o_ <= 2; o_ <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o_));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o_));
        }
        const float c0 = (mx0 == -INFINITY) ? 1.f : __expf(m0 - mx0);
        const float c1 = (mx1 == -INFINITY) ? 1.f : __expf(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        uint32_t pa[4][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float e0 = (m0 == -INFINITY) ? 0.f : __expf(sacc[j][0] - m0);
            const float e1 = (m0 == -INFINITY) ? 0.f : __expf(sacc[j][1] - m0);
            const float e2 = (m1 == -INFINITY) ? 0.f : __expf(sacc[j][2] - m1);
            const float e3 = (m1 == -INFINITY) ? 0.f : __expf(sacc[j][3] - m1);
            l0 = l0 * (j == 0 ? c0 : 1.f) + e0 + e1;
            l1 = l1 * (j == 0 ? c1 : 1.f) + e2 + e3;
            const int kk = j >> 1, hi = j & 1;
            pa[kk][hi * 2 + 0] = pack_h2(e0, e1);
            pa[kk][hi * 2 + 1] = pack_h2(e2, e3);
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            o[i][0] *= c0;
            o[i][1] *= c0;
            o[i][2] *= c1;
            o[i][3] *= c1;
        }
        // O += P V
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                const __half* vr = Vt + (nt * 8 + g) * FA_VS + kk * 16 + 2 * tig;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3])
                    : "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]), "r"(b0), "r"(b1));
            }
        }
    }
    // partial results: l needs the quad sum
    #pragma unroll
    for (int o_ = 1; o_ <= 2; o_ <<= 1) {
        l0 += __shfl_xor_sync(0xffffffff, l0, o_);
        l1 += __shfl_xor_sync(0xffffffff, l1, o_);
    }
    const size_t base = (size_t)z * PRE_ROWS_FA * 16;
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        const int d = nt * 8 + 2 * tig;
        if (r0 < nrows) {
            float* op = Opart + ((base + (size_t)r0 * 16 + h) * 256 + d);
            op[0] = o[nt][0];
            op[1] = o[nt][1];
        }
        if (r1 < nrows) {
            float* op = Opart + ((base + (size_t)r1 * 16 + h) * 256 + d);
            op[0] = o[nt][2];
            op[1] = o[nt][3];
        }
    }
    if (tig == 0) {
        if (r0 < nrows) MLpart[base + (size_t)r0 * 16 + h] = make_float2(m0, l0);
        if (r1 < nrows) MLpart[base + (size_t)r1 * 16 + h] = make_float2(m1, l1);
    }
}

// Merge key splits, normalize, apply the sigmoid output gate.  Grid (16 heads, nrows), 256 threads.
__global__ void __launch_bounds__(256) k_fa_combine(const float* __restrict__ Opart, const float2* __restrict__ MLpart,
                                                    int nsplit, const int* __restrict__ pos_arr,
                                                    const float* __restrict__ P, int ks, size_t pstride,
                                                    __half* __restrict__ X) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (pos_arr[r] < 0) { X[(size_t)r * HID + h * 256 + d] = __float2half(0.f); return; }
    float M = -INFINITY;
    for (int z = 0; z < nsplit; ++z) M = fmaxf(M, MLpart[(size_t)z * PRE_ROWS_FA * 16 + r * 16 + h].x);
    float Ls = 0.f, o = 0.f;
    for (int z = 0; z < nsplit; ++z) {
        const float2 ml = MLpart[(size_t)z * PRE_ROWS_FA * 16 + r * 16 + h];
        if (ml.x == -INFINITY) continue;
        const float f = __expf(ml.x - M);
        Ls += ml.y * f;
        o += Opart[(((size_t)z * PRE_ROWS_FA + r) * 16 + h) * 256 + d] * f;
    }
    const float gate = sum_slices(P, ks, pstride, (size_t)r * ATT_IN + h * 512 + 256 + d);
    X[(size_t)r * HID + h * 256 + d] = to_act((o / Ls) / (1.f + expf(-gate)));
}

// SwiGLU: X12[b][i] = silu(g) * u
__global__ void __launch_bounds__(256) k_swiglu(const float* __restrict__ P, int ks, size_t pstride,
                                                __half* __restrict__ X) {
    const int i = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    const float g = sum_slices(P, ks, pstride, (size_t)b * (2 * FFN) + i);
    const float u = sum_slices(P, ks, pstride, (size_t)b * (2 * FFN) + FFN + i);
    X[(size_t)b * FFN + i] = to_act(silu(g) * u);
}

// -----------------------------------------------------------------------------
// MTP (multi-token prediction) draft head + speculative decoding helpers
// -----------------------------------------------------------------------------
constexpr int RMAX = 5;  // max rows per slot in a verify pass (k <= 4 drafts)

__device__ __forceinline__ void block_copy_row(__half* __restrict__ dst, const __half* __restrict__ src) {
    for (int i = threadIdx.x; i < HID / 8; i += blockDim.x)
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
}

// X[r] = [ rms(embed(tok[r])) * norm_e | rms(hid[hrow[r]]) * norm_h ]  (fp16, 8192 wide)
__global__ void __launch_bounds__(256) k_mtp_in(const __nv_bfloat16* __restrict__ emb, const int* __restrict__ tok,
                                                const __half* __restrict__ hid, const int* __restrict__ hrow,
                                                const float* __restrict__ norm_e, const float* __restrict__ norm_h,
                                                __half* __restrict__ X) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int t = min(max(tok[r], 0), VOCAB - 1);
    const __nv_bfloat16* e = emb + (size_t)t * HID;
    const __half* hh = hid + (size_t)(hrow ? hrow[r] : r) * HID;
    float ve[16], vh[16], se = 0.f, sh = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = threadIdx.x + i * 256;
        ve[i] = __bfloat162float(e[c]);
        vh[i] = __half2float(hh[c]);
        se += ve[i] * ve[i];
        sh += vh[i] * vh[i];
    }
    const float re = rsqrtf(block_sum<256>(se, red) / HID + EPS);
    const float rh = rsqrtf(block_sum<256>(sh, red) / HID + EPS);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = threadIdx.x + i * 256;
        X[(size_t)r * 2 * HID + c] = to_act(ve[i] * re * norm_e[c]);
        X[(size_t)r * 2 * HID + HID + c] = to_act(vh[i] * rh * norm_h[c]);
    }
}

// First draft pass rows: slot s, row i in [0,R) covers verified position cur_pos-1-(R-1-i), i.e. index
// j = acc - (R-1) + i of the previous verify (rows j < 0 are padding).  Input = (token after it, its hidden).
__global__ void k_spec_prep_mtp(int n, int R, const int* __restrict__ acc, const int* __restrict__ vout,
                                const int* __restrict__ cur_tok, const int* __restrict__ cur_pos,
                                int* __restrict__ mtok, int* __restrict__ mpos, int* __restrict__ hrow) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n * R) return;
    const int s = r / R, i = r % R;
    const int j = acc[s] - (R - 1) + i;
    const int p = cur_pos[s] - 1 - (R - 1 - i);
    const bool ok = j >= 0 && p >= 0;
    mtok[r] = ok ? (i == R - 1 ? cur_tok[s] : vout[s * RMAX + j]) : 0;
    mpos[r] = ok ? p : -1;
    hrow[r] = s * RMAX + (ok ? j : 0);
}

// After the first draft pass: draft 1 and the MTP hidden of the last row of each slot.
__global__ void __launch_bounds__(256) k_spec_gather(int R, const int* __restrict__ dout, const __half* __restrict__ X4,
                                                     int* __restrict__ draft, __half* __restrict__ mh,
                                                     int* __restrict__ ctok, int* __restrict__ cpos,
                                                     const int* __restrict__ cur_pos) {
    const int s = blockIdx.x, r = s * R + R - 1;
    block_copy_row(mh + (size_t)s * HID, X4 + (size_t)r * HID);
    if (threadIdx.x == 0) {
        draft[s * RMAX] = dout[r];
        ctok[s] = dout[r];
        cpos[s] = cur_pos[s];
    }
}

// After chain draft step j (1 row per slot).
__global__ void __launch_bounds__(256) k_spec_chain(int j, const int* __restrict__ dout, const __half* __restrict__ X4,
                                                    int* __restrict__ draft, __half* __restrict__ mh,
                                                    int* __restrict__ ctok, int* __restrict__ cpos) {
    const int s = blockIdx.x;
    block_copy_row(mh + (size_t)s * HID, X4 + (size_t)s * HID);
    if (threadIdx.x == 0) {
        draft[s * RMAX + j] = dout[s];
        ctok[s] = dout[s];
        cpos[s] += 1;
    }
}

// Verify rows: slot s row i = token at cur_pos + i (current token, then drafts).
__global__ void k_spec_prep_verify(int n, int R, const int* __restrict__ cur_tok, const int* __restrict__ cur_pos,
                                   const int* __restrict__ draft, int* __restrict__ vtok, int* __restrict__ vpos) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n * R) return;
    const int s = r / R, i = r % R;
    vtok[r] = i == 0 ? cur_tok[s] : draft[s * RMAX + i - 1];
    vpos[r] = cur_pos[s] + i;
}

// After the verify pass: keep outputs/hidden per slot (stride RMAX) and count accepted drafts.
// R = 1 with no drafts is used after ordinary decode steps (acc = 0).
__global__ void k_spec_clear(int n, int slot0, int* __restrict__ pend) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pend[slot0 + i] = 0;
}

__global__ void __launch_bounds__(256) k_spec_post(int R, const int* __restrict__ dout, const __half* __restrict__ X4,
                                                   const int* __restrict__ draft, int* __restrict__ vout,
                                                   __half* __restrict__ vhid, int* __restrict__ acc,
                                                   int* __restrict__ pend, int* __restrict__ rprev) {
    const int s = blockIdx.x;
    for (int i = 0; i < R; ++i) block_copy_row(vhid + (size_t)(s * RMAX + i) * HID, X4 + (size_t)(s * R + i) * HID);
    if (threadIdx.x == 0) {
        int a = 0;
        while (a < R - 1 && draft[s * RMAX + a] == dout[s * R + a]) ++a;
        for (int i = 0; i < R; ++i) vout[s * RMAX + i] = dout[s * R + i];
        acc[s] = a;
        if (pend) {  // verify pass: rows 0..a become the slot's pending commit
            pend[s] = a + 1;
            if (s == 0) *rprev = R;
        }
    }
}

// Standalone commit (used when the next verify pass has a different row layout): replay pend[s] rows of the
// last verify pass.  Grid (32 heads, B slots, 24 layers), 128 threads.
__global__ void __launch_bounds__(128) k_spec_commit_delta(const int* __restrict__ pend, const int* __restrict__ rprev,
                                                           __half* __restrict__ state,
                                                           const float* __restrict__ rowbuf) {
    __shared__ float sk[128], sv[128], sdelta[128];
    __shared__ float sred[8][129];
    const int h = blockIdx.x, slot = blockIdx.y, l = blockIdx.z, tid = threadIdx.x;
    const int jg = tid & 15, ig = tid >> 4;
    const int j0 = jg * 8, i0 = ig * 16;
    const int nrep = pend[slot], rp = *rprev;
    if (!nrep) return;
    __half* S = state + ((size_t)slot * NSSM + l) * 32 * 16384 + (size_t)h * 16384;
    uint4 Sv[16];
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) Sv[ii] = *reinterpret_cast<const uint4*>(S + (size_t)(i0 + ii) * 128 + j0);
    for (int i = 0; i < nrep; ++i)
        delta_replay_row(Sv, rowbuf + (((size_t)(slot * rp + i) * NSSM + l) * 32 + h) * DROW, sk, sv, sdelta, sred,
                         tid, i0, j0, ig);
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) *reinterpret_cast<uint4*>(S + (size_t)(i0 + ii) * 128 + j0) = Sv[ii];
}

// Standalone conv commit.  Grid (32, B, 24).
__global__ void __launch_bounds__(256) k_spec_commit_conv(const int* __restrict__ pend, const int* __restrict__ rprev,
                                                          float* __restrict__ conv, const float* __restrict__ rawbuf) {
    const int c = blockIdx.x * 256 + threadIdx.x, slot = blockIdx.y, l = blockIdx.z;
    const int nrep = pend[slot], rp = *rprev;
    if (!nrep) return;
    float* st = conv + ((size_t)slot * NSSM + l) * 3 * CONV_CH;
    float s0 = st[c], s1 = st[CONV_CH + c], s2 = st[2 * CONV_CH + c];
    for (int i = 0; i < nrep; ++i) {
        s0 = s1;
        s1 = s2;
        s2 = rawbuf[((size_t)(slot * rp + i) * NSSM + l) * CONV_CH + c];
    }
    st[c] = s0;
    st[CONV_CH + c] = s1;
    st[2 * CONV_CH + c] = s2;
}

// -----------------------------------------------------------------------------
// Host side
// -----------------------------------------------------------------------------
struct LayerW {
    Mat in, out, gate_up, down;
    const float *conv_w, *ssm_a, *dt_bias, *ssm_norm;  // ssm
    const float *q_norm, *k_norm;                       // attn
};

struct GemmCfg {
    int ks, kchunk, nblk, z;  // K slices, K per slice, 256-column blocks, M split (kernel MT = mt / z)
};

struct Engine {
    int B, MT, Mp, ctx;
    cudaStream_t stream;
    cudaGraphExec_t graph = nullptr;         // greedy (fused argmax)
    cudaGraphExec_t graph_sample = nullptr;  // logits + temperature/top-k/top-p sampling
    // decode graphs for the first n slots only (n in buckets), so a lightly loaded server runs a small step
    std::vector<int> buckets;
    std::vector<cudaGraphExec_t> bgraph, bgraph_sample;
    float* logits = nullptr;                 // [Mrows][VOCAB]
    float2* scratch = nullptr;               // [Mrows][SAMPLE_CAP]
    float *d_temp, *d_topp, *h_temp, *h_topp;
    int *d_topk, *h_topk;
    unsigned long long *d_seed, *h_seed;
    bool samp_dirty = true;
    char* d_weights = nullptr;
    char* h_weights = nullptr;
    size_t weights_bytes = 0;
    __nv_bfloat16* h_embed = nullptr;   // pinned mapped host
    __nv_bfloat16* d_embed = nullptr;   // device alias
    LayerW L[NLAYER];
    Mat lm_head;
    const float *norm_attn, *norm_post, *norm_out;

    float* xres;
    __half *X4, *X12;  // GEMM inputs (fp16)
    float* P;
    size_t P_elems;
    float* conv_out;
    float* conv_state;   // [B][24][3][8192]
    __half* ssm_state;   // [B][24][32][128][128]
    float* qbuf;         // [B][16][256]
    void *kcache, *vcache;           // [natt_kv][kv_pages * 16][4][256] in kv_fmt
    __half *ksc = nullptr, *vsc = nullptr;  // [natt_kv][kv_pages * 16][4][KV_NG] scales (8-bit formats)
    int kv_fmt = 0;                  // KV_BF16 / KV_FP8 / KV_INT8
    int fa_Lmax = 0;                 // prefill: keys visible to the current chunk (0 = use the decode kernel)
    float* fa_O = nullptr;           // [FA_SPLIT][64][16][256] flash-attention partial outputs
    float2* fa_ML = nullptr;         // [FA_SPLIT][64][16] (max, sum)
    int kv_pages = 0, maxp = 0;      // pool size; pages per slot (ctx / 16)
    int *d_tbl = nullptr, *h_tbl = nullptr;  // [B][maxp] page table (-1 = none; device copy uses 0)
    std::vector<int> free_pages;
    bool tbl_dirty = true;
    float2* cand;        // [Mp][VOCAB/32]
    int *d_tok, *d_pos, *d_out;
    int *h_tok, *h_pos, *h_out;      // pinned
    int *d_ptok = nullptr, *d_ppos = nullptr, *h_pbuf = nullptr;  // prefill chunk
    float* d_dbg = nullptr;
    size_t vram = 0;

    // ---- MTP speculative decoding ----
    bool has_mtp = false;
    char* d_mtpw = nullptr;
    Mat m_fc, m_in, m_out, m_gu, m_down, m_lm;  // m_lm: draft LM head over a reduced vocabulary
    const int* m_lm_map = nullptr;
    const float *m_norm_e, *m_norm_h, *m_norm_in, *m_norm_post, *m_q_norm, *m_k_norm, *m_norm_out;
    int natt_kv = NATT;            // KV layers allocated (NATT + 1 with MTP)
    float* d_drow = nullptr;       // [rows][24][32][DROW]   delta-rule inputs of verify rows
    float* d_craw = nullptr;       // [rows][24][8192]       conv inputs of verify rows
    int* d_pend = nullptr;         // [B] rows of the last verify still to replay into the recurrent state
    int* d_rprev = nullptr;        // rows per slot of that verify pass
    bool pend_host = false;        // some slot may have a pending commit
    int rprev_host = 0;
    int *d_acc, *d_vout, *d_draft, *d_ctok, *d_cpos, *d_mtok, *d_mpos, *d_hrow, *d_vtok, *d_vpos;
    __half *d_vhid, *d_mh, *d_phid;
    int *h_acc = nullptr, *h_vout = nullptr;
    std::vector<int> kmax;                                    // per bucket
    std::vector<std::vector<cudaGraphExec_t>> sgraph[2];      // [sample][bucket][k] (k = 0 unused), built lazily
    std::vector<std::vector<long long>> sused[2];             // last use stamp
    int spec_cap = 8, spec_live = 0;                          // resident round graphs: limit, count
    long long spec_stamp = 0;
    size_t spec_graph_bytes = 0;                              // measured device memory per round graph
    std::vector<float> t_step;                                // per bucket, ms
    std::vector<std::vector<float>> t_spec;                   // [bucket][k], ms
    float alpha[RMAX] = {0.9f, 0.85f, 0.8f, 0.75f, 0.7f};      // P(draft j accepted | j-1 accepted), EMA
    int last_k = 0;
    long long spec_rounds = 0, spec_tokens = 0;
};

constexpr int PRE_MT = 4;            // prefill chunk = 64 tokens
constexpr int PRE_ROWS = PRE_MT * 16;
int g_slots[5] = {72, 72, 72, 72, 72};
  // resident GEMM blocks per MT (SMs x blocks/SM)
std::unordered_map<long long, int> g_ks;  // autotuned split-K per (N, K, MT)
std::unordered_map<long long, int> g_z;   // autotuned M split per (N, K, MT)
inline long long shape_key(int N, int K, int mt) { return ((long long)N << 32) | ((long long)K << 4) | mt; }

// Default split-K: fill whole waves of resident blocks; overridden by autotune results.
GemmCfg pick_cfg(int N, int K, int mt) {
    const int nblk = (N / 32 + 7) / 8;
    const int nsb = K / 256;
    const int slots = g_slots[mt];
    int best = 1;
    double best_score = -1;
    for (int c = 1; c <= nsb; ++c) {
        if (nsb % c) continue;
        const int blocks = nblk * c;
        const int waves = (blocks + slots - 1) / slots;
        const double eff = (double)blocks / (waves * slots);
        const double score = eff - 0.01 * c - (blocks < slots ? 0.5 : 0.0);
        if (score > best_score) { best_score = score; best = c; }
    }
    auto it = g_ks.find(shape_key(N, K, mt));
    if (it != g_ks.end()) best = it->second;
    if (getenv("Q35_KS")) {
        const int f = atoi(getenv("Q35_KS"));
        if (f > 0 && nsb % f == 0) best = f;
    }
    int z = 1;
    auto iz = g_z.find(shape_key(N, K, mt));
    if (iz != g_z.end()) z = iz->second;
    if (getenv("Q35_Z")) {
        const int f = atoi(getenv("Q35_Z"));
        if (f > 0 && mt % f == 0) z = f;
    }
    return {best, K / best, nblk, z};
}

template <int MT>
void launch_gemm_t(Engine& E, const __half* X, const Mat& W, bool argmax, float* out, const GemmCfg& c) {
    if (out) {  // full output, single K slice (logits)
        k_gemm_w4g32<MT, false><<<dim3(c.nblk * c.z, 1), 256, 0, E.stream>>>(X, W, W.K, out, nullptr, c.z);
    } else if (argmax) {
        k_gemm_w4g32<MT, true><<<dim3(c.nblk * c.z, 1), 256, 0, E.stream>>>(X, W, W.K, nullptr, E.cand, c.z);
    } else {
        k_gemm_w4g32<MT, false><<<dim3(c.nblk * c.z, c.ks), 256, 0, E.stream>>>(X, W, c.kchunk, E.P, nullptr, c.z);
    }
    CK(cudaGetLastError());
}

// GEMM over mt*16 rows of X. Returns the number of K slices written to E.P (layout [ks][mt*16][N]).
int launch_gemm(Engine& E, const __half* X, const Mat& W, int mt, bool argmax = false, float* out = nullptr) {
    GemmCfg c = pick_cfg(W.N, W.K, mt);
    if (argmax || out) { c.ks = 1; c.kchunk = W.K; }
    switch (mt / c.z) {
        case 1: launch_gemm_t<1>(E, X, W, argmax, out, c); break;
        case 2: launch_gemm_t<2>(E, X, W, argmax, out, c); break;
        case 3: launch_gemm_t<3>(E, X, W, argmax, out, c); break;
        case 4: launch_gemm_t<4>(E, X, W, argmax, out, c); break;
        default: fprintf(stderr, "unsupported MT=%d\n", mt / c.z); exit(1);
    }
    return c.ks;
}

// Time each (M split, split-K) choice on the real weights (rotating over layers so L2 does not help).
// mats[0].N == VOCAB marks the LM head (fused argmax, single K slice: only the M split is tuned).
void autotune(Engine& E, const std::vector<std::vector<Mat>>& groups, int mt) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (const auto& mats : groups) {
        const int N = mats[0].N, K = mats[0].K, nsb = K / 256;
        const bool lm = (N == VOCAB) || (E.has_mtp && N == E.m_lm.N && K == HID && N != HID);
        const __half* X = (K == HID) ? E.X4 : E.X12;
        const long long key = shape_key(N, K, mt);
        float best_ms = 1e30f;
        int best_c = 1, best_z = 1;
        for (int z = 1; z <= mt; ++z) {
            if (mt % z) continue;
            for (int c = 1; c <= (lm ? 1 : std::min(nsb, 16)); ++c) {
                if (nsb % c) continue;
                if (!lm && (size_t)c * mt * 16 * N > E.P_elems) continue;
                g_ks[key] = c;
                g_z[key] = z;
                const int reps = lm ? 3 : 3 * (int)mats.size();
                launch_gemm(E, X, mats[0], mt, lm);
                CK(cudaEventRecord(a, E.stream));
                for (int i = 0; i < reps; ++i) launch_gemm(E, X, mats[i % mats.size()], mt, lm);
                CK(cudaEventRecord(b, E.stream));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                ms /= reps;
                if (ms < best_ms) { best_ms = ms; best_c = c; best_z = z; }
            }
        }
        g_ks[key] = best_c;
        g_z[key] = best_z;
        if (getenv("Q35_VERBOSE"))
            fprintf(stderr, "autotune N=%d K=%d MT=%d -> ks=%d z=%d (%.1f us)\n", N, K, mt, best_c, best_z,
                    1000.f * best_ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

template <int KVF>
void launch_attn_t(Engine& E, int layer, int ks, size_t ps, const float* qn, const float* kn, const int* pos,
                   int nrows, int pslot, int R) {
    const size_t esz = KVF == KV_BF16 ? 2 : 1;
    const size_t lay = (size_t)layer * E.kv_pages * KV_PAGE * 1024;
    char* kc = (char*)E.kcache + lay * esz;
    char* vc = (char*)E.vcache + lay * esz;
    __half* ksc = E.ksc ? E.ksc + lay / 256 * KV_NG : nullptr;
    __half* vsc = E.vsc ? E.vsc + lay / 256 * KV_NG : nullptr;
    k_attn_prep<KVF><<<dim3(24, nrows), 256, 0, E.stream>>>(E.P, ks, ps, qn, kn, pos, E.d_tbl, E.maxp, E.qbuf, kc, vc,
                                                            ksc, vsc, pslot, R);
    if (pslot >= 0 && E.fa_Lmax > 0 && nrows >= 8 && !getenv("Q35_NO_FA")) {  // prefill chunk: flash attention
        const int ntiles = (E.fa_Lmax + FA_KT - 1) / FA_KT;
        const int nsplit = std::min({FA_SPLIT, ntiles, std::max(1, ntiles / 2)});
        const int tps = (ntiles + nsplit - 1) / nsplit;
        const int nz = (ntiles + tps - 1) / tps;
        static bool attr = false;
        if (!attr) {
            CK(cudaFuncSetAttribute(k_fa_prefill<KV_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)FA_SMEM));
            CK(cudaFuncSetAttribute(k_fa_prefill<KV_FP8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)FA_SMEM));
            CK(cudaFuncSetAttribute(k_fa_prefill<KV_INT8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)FA_SMEM));
            attr = true;
        }
        k_fa_prefill<KVF><<<dim3(16, nz), 128, FA_SMEM, E.stream>>>(E.qbuf, kc, vc, ksc, vsc, pos, E.d_tbl, E.maxp,
                                                                     pslot, nrows, E.fa_Lmax, tps, E.fa_O, E.fa_ML);
        k_fa_combine<<<dim3(16, nrows), 256, 0, E.stream>>>(E.fa_O, E.fa_ML, nz, pos, E.P, ks, ps, E.X4);
        return;
    }
    // key splits: enough for the longest row this engine can hold (rows that need fewer exit early)
    const int maxL = std::min(E.ctx, E.kv_pages * KV_PAGE);
    const int nz = std::min(DEC_SPLIT, (maxL + DEC_SPLIT_TOK - 1) / DEC_SPLIT_TOK);
    k_attn_decode<KVF><<<dim3(4, nrows, nz), 256, 0, E.stream>>>(E.qbuf, kc, vc, ksc, vsc, pos, E.d_tbl, E.maxp, E.P,
                                                                 ks, ps, E.X4, pslot, R, E.fa_O, E.fa_ML);
    if (nz > 1) k_attn_dcombine<<<dim3(16, nrows), 256, 0, E.stream>>>(E.fa_O, E.fa_ML, pos, E.P, ks, ps, E.X4);
}

void launch_attn(Engine& E, int layer, int ks, size_t ps, const float* qn, const float* kn, const int* pos, int nrows,
                 int pslot, int R) {
    if (E.kv_fmt == KV_FP8) launch_attn_t<KV_FP8>(E, layer, ks, ps, qn, kn, pos, nrows, pslot, R);
    else if (E.kv_fmt == KV_INT8) launch_attn_t<KV_INT8>(E, layer, ks, ps, qn, kn, pos, nrows, pslot, R);
    else launch_attn_t<KV_BF16>(E, layer, ks, ps, qn, kn, pos, nrows, pslot, R);
}

// ---- optional eager-mode profiler: PROF(stream, "label") marks the end of a labelled section ----
struct Prof {
    std::vector<std::pair<std::string, cudaEvent_t>> ev;
};
Prof* g_prof = nullptr;
inline void PROF(cudaStream_t s, const char* label) {
    if (!g_prof) return;
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, s));
    g_prof->ev.push_back({label, e});
}

// One forward pass over `nrows` rows.
//   decode : pslot = -1, row b = slot b, tok/pos per row.
//   prefill: pslot = slot, rows are consecutive prompt tokens of that slot.
// Writes greedy next token of every row to E.d_out.
// sample_rows: 0 -> fused greedy argmax for all rows; >0 -> write logits, sample the last sample_rows rows.
void enqueue_pass(Engine& E, const int* d_tok, const int* d_pos, int nrows, int mt, int pslot, float* dbg,
                  int sample_rows = 0, int R = 1, bool snap = false) {
    const int Mp = mt * 16;
    cudaStream_t s = E.stream;
    const int gy = pslot < 0 ? nrows / R : 1;  // grid.y for the sequential SSM kernels (one block row per slot)
    auto pending = [&](int ssm_i) {
        Pending pd{nullptr, nullptr, nullptr, nullptr};
        if (E.d_pend) {
            pd.pend = E.d_pend;
            pd.rprev = E.d_rprev;
            pd.drow = E.d_drow + (size_t)ssm_i * 32 * DROW;
            pd.craw = E.d_craw + (size_t)ssm_i * CONV_CH;
        }
        return pd;
    };
    k_embed_norm<<<nrows, 256, 0, s>>>(E.d_embed, d_tok, E.norm_attn, E.xres, E.X4);
    CK(cudaGetLastError());
    PROF(s, "embed");
    int ssm_i = 0, att_i = 0;
    // (pending commits are replayed inside the SSM kernels; cleared after the last SSM layer below)
    for (int l = 0; l < NLAYER; ++l) {
        const LayerW& w = E.L[l];
        int ks = launch_gemm(E, E.X4, w.in, mt);
        PROF(s, is_attn(l) ? "gemm attn_in" : "gemm ssm_in");
        if (!is_attn(l)) {
            const size_t ps = (size_t)Mp * SSM_IN;
            k_ssm_conv<<<dim3(CONV_CH / 256, gy), 256, 0, s>>>(E.P, ks, ps, w.conv_w,
                                                               E.conv_state + (size_t)ssm_i * 3 * CONV_CH,
                                                               (size_t)NSSM * 3 * CONV_CH, E.conv_out, pslot, nrows, R,
                                                               snap ? E.d_craw + (size_t)ssm_i * CONV_CH : nullptr,
                                                               (size_t)NSSM * CONV_CH, pending(ssm_i));
            PROF(s, "ssm conv");
            k_ssm_delta<<<dim3(32, gy), 128, 0, s>>>(E.conv_out, E.P, ks, ps, w.ssm_a, w.dt_bias, w.ssm_norm,
                                                     E.ssm_state + (size_t)ssm_i * 32 * 16384,
                                                     (size_t)NSSM * 32 * 16384, E.X4, pslot, nrows, R,
                                                     snap ? E.d_drow + (size_t)ssm_i * 32 * DROW : nullptr,
                                                     (size_t)NSSM * 32 * DROW, pending(ssm_i));
            PROF(s, "ssm delta");
            ++ssm_i;
        } else {
            const size_t ps = (size_t)Mp * ATT_IN;
            launch_attn(E, att_i, ks, ps, w.q_norm, w.k_norm, d_pos, nrows, pslot, R);
            PROF(s, "attention");
            ++att_i;
        }
        CK(cudaGetLastError());
        ks = launch_gemm(E, E.X4, w.out, mt);
        PROF(s, "gemm out");
        k_add_norm<<<nrows, 256, 0, s>>>(E.xres, E.P, ks, (size_t)Mp * HID, E.norm_post + (size_t)l * HID, E.X4);
        PROF(s, "add_norm");
        ks = launch_gemm(E, E.X4, w.gate_up, mt);
        PROF(s, "gemm gate_up");
        k_swiglu<<<dim3(FFN / 256, nrows), 256, 0, s>>>(E.P, ks, (size_t)Mp * 2 * FFN, E.X12);
        PROF(s, "swiglu");
        ks = launch_gemm(E, E.X12, w.down, mt);
        PROF(s, "gemm down");
        const float* nw = (l + 1 < NLAYER) ? E.norm_attn + (size_t)(l + 1) * HID : E.norm_out;
        k_add_norm<<<nrows, 256, 0, s>>>(E.xres, E.P, ks, (size_t)Mp * HID, nw, E.X4);
        PROF(s, "add_norm");
        CK(cudaGetLastError());
        if (dbg)
            CK(cudaMemcpyAsync(dbg + (size_t)l * nrows * HID, E.xres, (size_t)nrows * HID * 4,
                               cudaMemcpyDeviceToDevice, s));
        if (E.d_pend && l == NLAYER - 2) {  // last SSM layer done: pending commits of these slots are applied
            const int ns = pslot < 0 ? nrows / R : 1;
            k_spec_clear<<<(ns + 63) / 64, 64, 0, s>>>(ns, pslot < 0 ? 0 : pslot, E.d_pend);
        }
    }
    if (sample_rows == 0) {
        launch_gemm(E, E.X4, E.lm_head, mt, true);
        k_argmax<<<nrows, 1024, 0, s>>>(E.cand, VOCAB / 32, E.d_out);
    } else {
        launch_gemm(E, E.X4, E.lm_head, mt, false, E.logits);
        k_sample<<<sample_rows, 1024, 0, s>>>(E.logits, nrows - sample_rows, E.d_temp, E.d_topk, E.d_topp, E.d_seed,
                                               d_pos, pslot, R, E.scratch, E.d_out);
    }
    CK(cudaGetLastError());
    PROF(s, "lm_head+argmax/sample");
}

// MTP draft layer over nrows rows: input (embedding of tok[r], hidden hid[hrow[r]]) at position pos[r]
// (pos < 0: padding row).  Leaves the normed MTP hidden in X4 and, if lm, the greedy draft token in d_out.
void enqueue_mtp(Engine& E, const int* tok, const __half* hid, const int* hrow, const int* pos, int nrows, int mt,
                 int pslot, int R, bool lm) {
    const int Mp = mt * 16;
    cudaStream_t s = E.stream;
    k_mtp_in<<<nrows, 256, 0, s>>>(E.d_embed, tok, hid, hrow, E.m_norm_e, E.m_norm_h, E.X12);
    int ks = launch_gemm(E, E.X12, E.m_fc, mt);
    CK(cudaMemsetAsync(E.xres, 0, (size_t)nrows * HID * sizeof(float), s));
    k_add_norm<<<nrows, 256, 0, s>>>(E.xres, E.P, ks, (size_t)Mp * HID, E.m_norm_in, E.X4);
    ks = launch_gemm(E, E.X4, E.m_in, mt);
    const size_t ps = (size_t)Mp * ATT_IN;
    launch_attn(E, NATT, ks, ps, E.m_q_norm, E.m_k_norm, pos, nrows, pslot, R);
    ks = launch_gemm(E, E.X4, E.m_out, mt);
    k_add_norm<<<nrows, 256, 0, s>>>(E.xres, E.P, ks, (size_t)Mp * HID, E.m_norm_post, E.X4);
    ks = launch_gemm(E, E.X4, E.m_gu, mt);
    k_swiglu<<<dim3(FFN / 256, nrows), 256, 0, s>>>(E.P, ks, (size_t)Mp * 2 * FFN, E.X12);
    ks = launch_gemm(E, E.X12, E.m_down, mt);
    k_add_norm<<<nrows, 256, 0, s>>>(E.xres, E.P, ks, (size_t)Mp * HID, E.m_norm_out, E.X4);
    if (lm) {
        launch_gemm(E, E.X4, E.m_lm, mt, true);
        k_argmax<<<nrows, 1024, 0, s>>>(E.cand, E.m_lm.N / 32, E.d_out, E.m_lm_map);
    }
    CK(cudaGetLastError());
}

// One speculative round for slots [0, n): k drafts from the MTP head, then one verify pass of n*(k+1) rows.
// Device inputs: d_tok/d_pos = current token / position per slot; d_acc/d_vout/d_vhid from the previous round.
void enqueue_spec(Engine& E, int n, int k, bool sample) {
    cudaStream_t s = E.stream;
    const int R = k + 1, rows = n * R, mt = (rows + 15) / 16, mt1 = (n + 15) / 16;
    k_spec_prep_mtp<<<(rows + 63) / 64, 64, 0, s>>>(n, R, E.d_acc, E.d_vout, E.d_tok, E.d_pos, E.d_mtok, E.d_mpos,
                                                     E.d_hrow);
    PROF(s, "spec prep");
    Prof* saved = g_prof;
    g_prof = nullptr;
    enqueue_mtp(E, E.d_mtok, E.d_vhid, E.d_hrow, E.d_mpos, rows, mt, -1, R, true);
    g_prof = saved;
    PROF(s, "MTP first pass");
    k_spec_gather<<<n, 256, 0, s>>>(R, E.d_out, E.X4, E.d_draft, E.d_mh, E.d_ctok, E.d_cpos, E.d_pos);
    for (int j = 1; j < k; ++j) {
        g_prof = nullptr;
        enqueue_mtp(E, E.d_ctok, E.d_mh, nullptr, E.d_cpos, n, mt1, -1, 1, true);
        k_spec_chain<<<n, 256, 0, s>>>(j, E.d_out, E.X4, E.d_draft, E.d_mh, E.d_ctok, E.d_cpos);
        g_prof = saved;
    }
    PROF(s, "MTP chain");
    k_spec_prep_verify<<<(rows + 63) / 64, 64, 0, s>>>(n, R, E.d_tok, E.d_pos, E.d_draft, E.d_vtok, E.d_vpos);
    enqueue_pass(E, E.d_vtok, E.d_vpos, rows, mt, -1, nullptr, sample ? rows : 0, R, true);
    k_spec_post<<<n, 256, 0, s>>>(R, E.d_out, E.X4, E.d_draft, E.d_vout, E.d_vhid, E.d_acc, E.d_pend, E.d_rprev);
    CK(cudaGetLastError());
    PROF(s, "spec post");
}

void enqueue_step(Engine& E, float* dbg, bool sample = false, int n = 0) {
    if (n <= 0) n = E.B;
    enqueue_pass(E, E.d_tok, E.d_pos, n, (n + 15) / 16, -1, dbg, sample ? n : 0);
    if (E.has_mtp)  // keep the draft head's inputs current, so a speculative round can follow any step
        k_spec_post<<<n, 256, 0, E.stream>>>(1, E.d_out, E.X4, E.d_draft, E.d_vout, E.d_vhid, E.d_acc, nullptr,
                                             nullptr);
}

void init_slots() {
    int dev, sms, nb = 1;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_gemm_w4g32<1, false>, 256, 0)); g_slots[1] = sms * std::max(nb, 1);
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_gemm_w4g32<2, false>, 256, 0)); g_slots[2] = sms * std::max(nb, 1);
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_gemm_w4g32<3, false>, 256, 0)); g_slots[3] = sms * std::max(nb, 1);
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_gemm_w4g32<4, false>, 256, 0)); g_slots[4] = sms * std::max(nb, 1);
}

template <typename T>
T* dmalloc(Engine& E, size_t n, bool zero = true) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    if (zero) CK(cudaMemset(p, 0, n * sizeof(T)));
    E.vram += n * sizeof(T);
    return p;
}

static float time_graph(Engine* E, cudaGraphExec_t g, int iters = 6) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(g, E->stream));
    CK(cudaGraphLaunch(g, E->stream));
    CK(cudaEventRecord(a, E->stream));
    for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(g, E->stream));
    CK(cudaEventRecord(b, E->stream));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

void reset_all_slots(Engine* E);

void destroy_graphs(Engine* E) {
    CK(cudaStreamSynchronize(E->stream));
    for (auto g : E->bgraph) cudaGraphExecDestroy(g);
    for (auto g : E->bgraph_sample) cudaGraphExecDestroy(g);
    E->bgraph.clear();
    E->bgraph_sample.clear();
    for (int smp = 0; smp < 2; ++smp)
        for (auto& v : E->sgraph[smp])
            for (auto& g : v)
                if (g) { cudaGraphExecDestroy(g); g = nullptr; }
}
bool ensure_pages_ext(Engine* E, int slot, int last_pos);
void upload_tbl_ext(Engine* E);

void drop_spec_graph(Engine* E, int bi, int k, int smp) {
    cudaGraphExec_t& g = E->sgraph[smp][bi][k];
    if (!g) return;
    CK(cudaStreamSynchronize(E->stream));
    cudaGraphExecDestroy(g);
    g = nullptr;
    E->spec_live--;
}

// Speculative-round graph for (bucket, k, sample), captured on first use; at most spec_cap stay resident
// (least recently used ones are dropped), since each holds a few MB of device memory.
cudaGraphExec_t get_spec_graph(Engine* E, int bi, int k, int smp) {
    cudaGraphExec_t& g = E->sgraph[smp][bi][k];
    E->sused[smp][bi][k] = ++E->spec_stamp;
    if (g) return g;
    const bool sizing = E->spec_graph_bytes == 0;
    while (!sizing && E->spec_live >= E->spec_cap) {
        int bs = -1, bb = 0, bk = 0;
        long long oldest = 0;
        for (int s2 = 0; s2 < 2; ++s2)
            for (size_t b2 = 0; b2 < E->sgraph[s2].size(); ++b2)
                for (int k2 = 1; k2 < RMAX; ++k2)
                    if (E->sgraph[s2][b2][k2] && (bs < 0 || E->sused[s2][b2][k2] < oldest)) {
                        bs = s2; bb = (int)b2; bk = k2; oldest = E->sused[s2][b2][k2];
                    }
        if (bs < 0) break;
        drop_spec_graph(E, bb, bk, bs);
    }
    cudaGraph_t cg;
    CK(cudaStreamBeginCapture(E->stream, cudaStreamCaptureModeGlobal));
    enqueue_spec(*E, E->buckets[bi], k, smp == 1);
    CK(cudaStreamEndCapture(E->stream, &cg));
    cudaError_t err = cudaGraphInstantiate(&g, cg, 0);
    if (err != cudaSuccess) {  // out of memory: drop every cached round graph and retry once
        cudaGetLastError();
        for (int s2 = 0; s2 < 2; ++s2)
            for (size_t b2 = 0; b2 < E->sgraph[s2].size(); ++b2)
                for (int k2 = 1; k2 < RMAX; ++k2) drop_spec_graph(E, (int)b2, k2, s2);
        err = cudaGraphInstantiate(&g, cg, 0);
        if (err != cudaSuccess) { cudaGetLastError(); g = nullptr; }
    }
    CK(cudaGraphDestroy(cg));
    if (g) E->spec_live++;
    return g;
}

// Set up speculative decoding: draft counts per bucket; with calibrate, time every round against plain steps.
void build_spec(Engine* E, bool calibrate) {
    if (getenv("Q35_SPEC_GRAPHS")) E->spec_cap = std::max(1, atoi(getenv("Q35_SPEC_GRAPHS")));
    const int nb = (int)E->buckets.size();
    E->kmax.assign(nb, 0);
    E->t_step.assign(nb, 0.f);
    E->t_spec.assign(nb, std::vector<float>(RMAX, 0.f));
    for (int smp = 0; smp < 2; ++smp) {
        E->sgraph[smp].assign(nb, std::vector<cudaGraphExec_t>(RMAX, nullptr));
        E->sused[smp].assign(nb, std::vector<long long>(RMAX, 0));
    }
    E->spec_live = 0;
    for (int bi = 0; bi < nb; ++bi) {
        const int n = E->buckets[bi];
        E->kmax[bi] = std::max(0, std::min(3, PRE_ROWS / n - 1));  // k = 4 is never the best choice in practice
    }
    if (!calibrate) {  // sizing pass: build every speculative graph once to measure their memory
        size_t f0, f1, tot;
        CK(cudaMemGetInfo(&f0, &tot));
        int cnt = 0;
        for (int bi = 0; bi < nb; ++bi)
            for (int k = 1; k <= E->kmax[bi]; ++k)
                for (int smp = 0; smp < 2; ++smp) cnt += get_spec_graph(E, bi, k, smp) != nullptr;
        CK(cudaMemGetInfo(&f1, &tot));
        E->spec_graph_bytes = std::max<size_t>(1, cnt ? (f0 > f1 ? f0 - f1 : 0) / cnt : 0);
        return;
    }
    // calibration at a moderate context position
    const int per_slot = (int)(E->free_pages.size() / E->B) * KV_PAGE;
    const int cp = std::max(0, std::min({256, E->ctx - RMAX - 1, per_slot - RMAX - 1}));
    for (int b = 0; b < E->B; ++b) {
        if (!ensure_pages_ext(E, b, cp + RMAX)) { fprintf(stderr, "MTP calibration: KV pool too small\n"); break; }
        E->h_tok[b] = 0;
        E->h_pos[b] = cp;
    }
    upload_tbl_ext(E);
    CK(cudaMemcpyAsync(E->d_tok, E->h_tok, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    CK(cudaMemcpyAsync(E->d_pos, E->h_pos, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    for (int bi = 0; bi < nb; ++bi) {
        E->t_step[bi] = time_graph(E, E->bgraph[bi]);
        for (int k = 1; k <= E->kmax[bi]; ++k) {  // build, time, drop (graphs are rebuilt on demand)
            cudaGraphExec_t g = get_spec_graph(E, bi, k, 0);
            E->t_spec[bi][k] = g ? time_graph(E, g) : 1e9f;
            drop_spec_graph(E, bi, k, 0);
        }
        if (getenv("Q35_VERBOSE")) {
            fprintf(stderr, "spec n=%2d: step %.2f ms", E->buckets[bi], E->t_step[bi]);
            for (int k = 1; k <= E->kmax[bi]; ++k) fprintf(stderr, " | k=%d %.2f ms", k, E->t_spec[bi][k]);
            fprintf(stderr, "\n");
        }
    }
    reset_all_slots(E);
}

// Apply all pending speculative commits now (needed before a verify pass with a different row layout).
void flush_pending(Engine* E) {
    if (!E->pend_host) return;
    k_spec_commit_delta<<<dim3(32, E->B, NSSM), 128, 0, E->stream>>>(E->d_pend, E->d_rprev, E->ssm_state, E->d_drow);
    k_spec_commit_conv<<<dim3(CONV_CH / 256, E->B, NSSM), 256, 0, E->stream>>>(E->d_pend, E->d_rprev, E->conv_state,
                                                                               E->d_craw);
    k_spec_clear<<<(E->B + 63) / 64, 64, 0, E->stream>>>(E->B, 0, E->d_pend);
    CK(cudaGetLastError());
    E->pend_host = false;
}

// Best number of drafts for bucket bi given the running acceptance estimates.
int choose_k(Engine* E, int bi) {
    int best = 0;
    double best_rate = 1.0 / E->t_step[bi];
    double e = 1.0, pr = 1.0;
    for (int k = 1; k <= E->kmax[bi]; ++k) {
        pr *= E->alpha[k - 1];
        e += pr;
        const double rate = e / E->t_spec[bi][k];
        if (rate > best_rate) { best_rate = rate; best = k; }
    }
    return best;
}

}  // namespace

extern "C" {

void* q35_create(const char* dir, int B, int ctx, int kv_tokens) {
    Engine* E = new Engine();
    E->B = B;
    E->MT = (B + 15) / 16;
    E->Mp = E->MT * 16;
    E->ctx = ctx;
    CK(cudaStreamCreateWithFlags(&E->stream, cudaStreamNonBlocking));
    init_slots();

    // ---- weights ----
    std::string d(dir);
    std::unordered_map<std::string, std::pair<size_t, size_t>> idx;
    {
        FILE* f = fopen((d + "/index.txt").c_str(), "r");
        if (!f) { fprintf(stderr, "cannot open %s/index.txt\n", dir); return nullptr; }
        char name[256];
        size_t off, nb;
        while (fscanf(f, "%255s %zu %zu", name, &off, &nb) == 3) {
            idx[name] = {off, nb};
            E->weights_bytes = std::max(E->weights_bytes, off + nb);
        }
        fclose(f);
    }
    const bool host_w = getenv("Q35_HOST_WEIGHTS") && atoi(getenv("Q35_HOST_WEIGHTS"));
    if (host_w) {  // debug mode for small-VRAM situations: weights read over PCIe
        CK(cudaHostAlloc(&E->h_weights, E->weights_bytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**)&E->d_weights, E->h_weights, 0));
    } else {
        CK(cudaMalloc(&E->d_weights, E->weights_bytes));
        E->vram += E->weights_bytes;
    }
    {
        FILE* f = fopen((d + "/weights.bin").c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open weights.bin\n"); return nullptr; }
        const size_t CH = 64ull << 20;
        void* buf;
        CK(cudaMallocHost(&buf, CH));
        size_t done = 0;
        while (done < E->weights_bytes) {
            size_t n = fread(buf, 1, std::min(CH, E->weights_bytes - done), f);
            if (n == 0) break;
            if (host_w) memcpy(E->h_weights + done, buf, n);
            else CK(cudaMemcpy(E->d_weights + done, buf, n, cudaMemcpyHostToDevice));
            done += n;
        }
        CK(cudaFreeHost(buf));
        fclose(f);
        if (done != E->weights_bytes) { fprintf(stderr, "short weights read\n"); return nullptr; }
    }
    auto ptr = [&](const std::string& n) -> const void* {
        auto it = idx.find(n);
        if (it == idx.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return E->d_weights + it->second.first;
    };
    auto mat = [&](const std::string& n, int N, int K) {
        Mat m;
        m.qw = (const uint4*)ptr(n + ".qw");
        m.sm = (const uint4*)ptr(n + ".sm");
        m.dd = (const uint4*)ptr(n + ".dd");
        m.N = N;
        m.K = K;
        int segs[9];
        const auto& e = idx.at(n + ".segs");
        if (host_w) memcpy(segs, E->h_weights + e.first, std::min<size_t>(e.second, sizeof(segs)));
        else CK(cudaMemcpy(segs, E->d_weights + e.first, std::min<size_t>(e.second, sizeof(segs)), cudaMemcpyDeviceToHost));
        m.nseg = segs[0];
        if (m.nseg < 1 || m.nseg > 4 || segs[2 * m.nseg] != N / 32) {
            fprintf(stderr, "bad segment table for %s\n", n.c_str());
            exit(1);
        }
        for (int i = 0; i < m.nseg; ++i) {
            m.fmt[i] = segs[1 + 2 * i];
            m.seg_end[i] = segs[2 + 2 * i];
            if (m.fmt[i] != 4) m.hp[i] = ptr(n + ".hp" + std::to_string(i));
        }
        return m;
    };
    for (int l = 0; l < NLAYER; ++l) {
        std::string p = "L" + std::to_string(l) + ".";
        LayerW& w = E->L[l];
        w.in = mat(p + "in", is_attn(l) ? ATT_IN : SSM_IN, HID);
        w.out = mat(p + "out", HID, HID);
        w.gate_up = mat(p + "gate_up", 2 * FFN, HID);
        w.down = mat(p + "down", HID, FFN);
        if (is_attn(l)) {
            w.q_norm = (const float*)ptr(p + "q_norm");
            w.k_norm = (const float*)ptr(p + "k_norm");
        } else {
            w.conv_w = (const float*)ptr(p + "conv_w");
            w.ssm_a = (const float*)ptr(p + "ssm_a");
            w.dt_bias = (const float*)ptr(p + "dt_bias");
            w.ssm_norm = (const float*)ptr(p + "ssm_norm");
        }
    }
    E->lm_head = mat("lm_head", VOCAB, HID);
    E->norm_attn = (const float*)ptr("norm_attn");
    E->norm_post = (const float*)ptr("norm_post");
    E->norm_out = (const float*)ptr("norm_out");

    // ---- optional MTP draft head (data/v2/mtp.bin from tools/v2/convert_mtp.py) ----
    {
        const char* env = getenv("Q35_MTP");
        FILE* f = (env && atoi(env) == 0) ? nullptr : fopen((d + "/mtp_index.txt").c_str(), "r");
        if (f && !host_w) {
            std::unordered_map<std::string, std::pair<size_t, size_t>> mi;
            size_t total = 0;
            char name[256];
            size_t off, nb;
            while (fscanf(f, "%255s %zu %zu", name, &off, &nb) == 3) {
                mi[name] = {off, nb};
                total = std::max(total, off + nb);
            }
            fclose(f);
            std::vector<char> hb(total);
            FILE* fb = fopen((d + "/mtp.bin").c_str(), "rb");
            if (fb && fread(hb.data(), 1, total, fb) == total) {
                CK(cudaMalloc(&E->d_mtpw, total));
                CK(cudaMemcpy(E->d_mtpw, hb.data(), total, cudaMemcpyHostToDevice));
                E->vram += total;
                auto mp = [&](const std::string& n) -> const void* {
                    auto it = mi.find(n);
                    if (it == mi.end()) { fprintf(stderr, "missing MTP tensor %s\n", n.c_str()); exit(1); }
                    return E->d_mtpw + it->second.first;
                };
                auto mm = [&](const std::string& n, int N, int K) {
                    Mat m;
                    m.qw = (const uint4*)mp(n + ".qw");
                    m.sm = (const uint4*)mp(n + ".sm");
                    m.dd = (const uint4*)mp(n + ".dd");
                    m.N = N;
                    m.K = K;
                    int segs[9];
                    memcpy(segs, hb.data() + mi.at(n + ".segs").first, std::min<size_t>(mi.at(n + ".segs").second, sizeof(segs)));
                    m.nseg = segs[0];
                    for (int i = 0; i < m.nseg; ++i) {
                        m.fmt[i] = segs[1 + 2 * i];
                        m.seg_end[i] = segs[2 + 2 * i];
                        if (m.fmt[i] != 4) m.hp[i] = mp(n + ".hp" + std::to_string(i));
                    }
                    return m;
                };
                E->m_fc = mm("M.fc", HID, 2 * HID);
                E->m_in = mm("M.in", ATT_IN, HID);
                E->m_out = mm("M.out", HID, HID);
                E->m_gu = mm("M.gate_up", 2 * FFN, HID);
                E->m_down = mm("M.down", HID, FFN);
                E->m_lm = mm("M.lm", (int)(mi.at("M.lm_map").second / 4), HID);
                E->m_lm_map = (const int*)mp("M.lm_map");
                E->m_norm_e = (const float*)mp("M.norm_e");
                E->m_norm_h = (const float*)mp("M.norm_h");
                E->m_norm_in = (const float*)mp("M.norm_in");
                E->m_norm_post = (const float*)mp("M.norm_post");
                E->m_q_norm = (const float*)mp("M.q_norm");
                E->m_k_norm = (const float*)mp("M.k_norm");
                E->m_norm_out = (const float*)mp("M.norm_out");
                E->has_mtp = true;
                E->natt_kv = NATT + 1;
            }
            if (fb) fclose(fb);
        } else if (f) {
            fclose(f);
        }
    }

    // ---- embedding table: pinned, mapped host memory (zero-copy row reads) ----
    {
        const size_t nb = (size_t)VOCAB * HID * 2;
        CK(cudaHostAlloc(&E->h_embed, nb, cudaHostAllocMapped));
        FILE* f = fopen((d + "/embed_bf16.bin").c_str(), "rb");
        if (!f || fread(E->h_embed, 1, nb, f) != nb) { fprintf(stderr, "cannot read embed_bf16.bin\n"); return nullptr; }
        fclose(f);
        CK(cudaHostGetDevicePointer((void**)&E->d_embed, E->h_embed, 0));
    }

    // ---- activations & state ----
    const int Mp = std::max(E->Mp, PRE_ROWS);  // rows of activation buffers (decode batch or prefill chunk)
    E->xres = dmalloc<float>(*E, (size_t)Mp * HID);
    E->X4 = dmalloc<__half>(*E, (size_t)Mp * HID);
    E->X12 = dmalloc<__half>(*E, (size_t)Mp * FFN);
    {
        size_t mx = 0;
        const int Ns[4] = {SSM_IN, ATT_IN, HID, 2 * FFN};
        const int Ks[4] = {HID, HID, HID, HID};
        (void)Ks;
        for (int i = 0; i < 4; ++i) mx = std::max(mx, (size_t)(i == 3 ? 4 : 16) * Mp * Ns[i]);
        mx = std::max(mx, (size_t)16 * Mp * HID);
        E->P_elems = mx;
        E->P = dmalloc<float>(*E, mx);
    }
    E->conv_out = dmalloc<float>(*E, (size_t)Mp * CONV_CH);
    E->conv_state = dmalloc<float>(*E, (size_t)B * NSSM * 3 * CONV_CH);
    E->ssm_state = dmalloc<__half>(*E, (size_t)B * NSSM * 32 * 16384);
    E->qbuf = dmalloc<float>(*E, (size_t)Mp * 16 * 256);
    E->cand = dmalloc<float2>(*E, (size_t)Mp * (VOCAB / 32));
    E->d_tok = dmalloc<int>(*E, B);
    E->d_pos = dmalloc<int>(*E, B);
    E->d_out = dmalloc<int>(*E, Mp);
    E->logits = dmalloc<float>(*E, (size_t)Mp * VOCAB, false);
    E->scratch = dmalloc<float2>(*E, (size_t)Mp * SAMPLE_CAP, false);
    E->d_temp = dmalloc<float>(*E, B);
    E->d_topp = dmalloc<float>(*E, B);
    E->d_topk = dmalloc<int>(*E, B);
    E->d_seed = dmalloc<unsigned long long>(*E, B);
    CK(cudaMallocHost(&E->h_temp, B * sizeof(float)));
    CK(cudaMallocHost(&E->h_topp, B * sizeof(float)));
    CK(cudaMallocHost(&E->h_topk, B * sizeof(int)));
    CK(cudaMallocHost(&E->h_seed, B * sizeof(unsigned long long)));
    for (int b = 0; b < B; ++b) { E->h_temp[b] = 0.f; E->h_topp[b] = 1.f; E->h_topk[b] = 0; E->h_seed[b] = 0x1234 + b; }
    E->maxp = (ctx + KV_PAGE - 1) / KV_PAGE;
    E->d_tbl = dmalloc<int>(*E, (size_t)B * E->maxp);
    CK(cudaMallocHost(&E->h_tbl, 2 * (size_t)B * E->maxp * sizeof(int)));  // [table | upload staging]
    for (int i = 0; i < B * E->maxp; ++i) E->h_tbl[i] = -1;
    static_assert(DEC_ROWS == PRE_ROWS_FA && DEC_SPLIT >= FA_SPLIT, "shared split buffers");
    E->fa_O = dmalloc<float>(*E, (size_t)DEC_SPLIT * DEC_ROWS * 16 * 256, false);
    E->fa_ML = dmalloc<float2>(*E, (size_t)DEC_SPLIT * DEC_ROWS * 16, false);
    E->d_ptok = dmalloc<int>(*E, PRE_ROWS);
    E->d_ppos = dmalloc<int>(*E, PRE_ROWS);
    CK(cudaMallocHost(&E->h_pbuf, 5 * PRE_ROWS * sizeof(int)));
    if (E->has_mtp) {
        // per-row recurrence inputs of a verify pass (replayed up to the accepted row on commit)
        E->d_drow = dmalloc<float>(*E, (size_t)Mp * NSSM * 32 * DROW, false);
        E->d_craw = dmalloc<float>(*E, (size_t)Mp * NSSM * CONV_CH, false);
        E->d_pend = dmalloc<int>(*E, B);
        E->d_rprev = dmalloc<int>(*E, 1);
        E->d_acc = dmalloc<int>(*E, B);
        E->d_vout = dmalloc<int>(*E, (size_t)B * RMAX);
        E->d_draft = dmalloc<int>(*E, (size_t)B * RMAX);
        E->d_ctok = dmalloc<int>(*E, B);
        E->d_cpos = dmalloc<int>(*E, B);
        E->d_mtok = dmalloc<int>(*E, Mp);
        E->d_mpos = dmalloc<int>(*E, Mp);
        E->d_hrow = dmalloc<int>(*E, Mp);
        E->d_vtok = dmalloc<int>(*E, Mp);
        E->d_vpos = dmalloc<int>(*E, Mp);
        E->d_vhid = dmalloc<__half>(*E, (size_t)B * RMAX * HID);
        E->d_mh = dmalloc<__half>(*E, (size_t)B * HID);
        E->d_phid = dmalloc<__half>(*E, (size_t)PRE_ROWS * HID);
        CK(cudaMallocHost(&E->h_acc, B * sizeof(int)));
        CK(cudaMallocHost(&E->h_vout, (size_t)B * RMAX * sizeof(int)));
    }
    {   // KV cache format: Q35_KV = bf16 | fp8 | int8
        const char* kv = getenv("Q35_KV");
        if (kv && !strcmp(kv, "fp8")) E->kv_fmt = KV_FP8;
        else if (kv && !strcmp(kv, "int8")) E->kv_fmt = KV_INT8;
        else if (kv && !strcmp(kv, "bf16")) E->kv_fmt = KV_BF16;
        else E->kv_fmt = KV_DEFAULT;
    }
    const size_t kv_esz = E->kv_fmt == KV_BF16 ? 2 : 1;
    // per page: K and V data (+ one fp32 scale per token and kv head for 8-bit formats)
    const size_t per_page = (size_t)E->natt_kv * KV_PAGE * (2 * 1024 * kv_esz + (kv_esz == 1 ? 2 * 4 * KV_NG * 2 : 0));
    auto alloc_pool = [&](size_t pages) {
        E->kv_pages = (int)pages;
        E->kcache = dmalloc<char>(*E, (size_t)E->natt_kv * pages * KV_PAGE * 1024 * kv_esz, false);
        E->vcache = dmalloc<char>(*E, (size_t)E->natt_kv * pages * KV_PAGE * 1024 * kv_esz, false);
        if (kv_esz == 1) {
            E->ksc = dmalloc<__half>(*E, (size_t)E->natt_kv * pages * KV_PAGE * 4 * KV_NG, false);
            E->vsc = dmalloc<__half>(*E, (size_t)E->natt_kv * pages * KV_PAGE * 4 * KV_NG, false);
        }
        E->free_pages.clear();
        for (int i = (int)pages - 1; i >= 0; --i) E->free_pages.push_back(i);
    };
    // automatic size: first build the graphs against a minimal pool to measure their memory, then give the
    // KV pool everything that is left except a small margin, and rebuild the graphs.
    const bool auto_pool = kv_tokens <= 0;
    alloc_pool(auto_pool ? (size_t)B : std::min((size_t)(kv_tokens + KV_PAGE - 1) / KV_PAGE, (size_t)B * E->maxp));
    CK(cudaMallocHost(&E->h_tok, B * sizeof(int)));
    CK(cudaMallocHost(&E->h_pos, B * sizeof(int)));
    CK(cudaMallocHost(&E->h_out, B * sizeof(int)));
    CK(cudaDeviceSynchronize());

    // ---- autotune split-K on real weights, then capture the decode step ----
    if (!host_w) {
        std::vector<std::vector<Mat>> groups(5);
        for (int l = 0; l < NLAYER; ++l) {
            groups[is_attn(l) ? 1 : 0].push_back(E->L[l].in);
            groups[2].push_back(E->L[l].out);
            groups[3].push_back(E->L[l].gate_up);
            groups[4].push_back(E->L[l].down);
        }
        groups.push_back({E->lm_head});
        if (E->has_mtp) { groups.push_back({E->m_fc}); groups.push_back({E->m_lm}); }
        for (int mt = 1; mt <= PRE_MT; ++mt) autotune(*E, groups, mt);
        if (E->MT > PRE_MT) autotune(*E, groups, E->MT);
    }

    for (int n : {1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64})
        if (n < B) E->buckets.push_back(n);
    E->buckets.push_back(B);
    for (int pass = auto_pool ? 0 : 1; pass < 2; ++pass) {
    size_t fr0 = 0, tot0;
    CK(cudaMemGetInfo(&fr0, &tot0));
    E->bgraph.clear();
    E->bgraph_sample.clear();
    for (int n : E->buckets) {
        for (int smp = 0; smp < 2; ++smp) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(E->stream, cudaStreamCaptureModeGlobal));
            enqueue_step(*E, nullptr, smp == 1, n);
            CK(cudaStreamEndCapture(E->stream, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphDestroy(g));
            (smp ? E->bgraph_sample : E->bgraph).push_back(ge);
        }
    }
    E->graph = E->bgraph.back();
    E->graph_sample = E->bgraph_sample.back();
    if (E->has_mtp) build_spec(E, pass == 1);
    if (pass == 0) {  // measure graph memory, then resize the pool and rebuild
        size_t fr1, fr, tot;
        CK(cudaMemGetInfo(&fr1, &tot));
        const size_t graphs_all = fr0 > fr1 ? fr0 - fr1 : 0;
        // memory the second build needs: decode graphs + at most spec_cap round graphs (+25%)
        const size_t spec_all = (size_t)E->spec_live * E->spec_graph_bytes;
        const size_t graphs_need = graphs_all - std::min(graphs_all, spec_all) +
                                   (size_t)(1.25 * E->spec_cap * E->spec_graph_bytes);
        const size_t dummy = (size_t)E->kv_pages * per_page;
        destroy_graphs(E);
        CK(cudaFree(E->kcache));
        CK(cudaFree(E->vcache));
        if (E->ksc) { CK(cudaFree(E->ksc)); CK(cudaFree(E->vsc)); E->ksc = E->vsc = nullptr; }
        E->vram -= dummy;
        CK(cudaDeviceSynchronize());
        CK(cudaMemGetInfo(&fr, &tot));
        // graph memory the driver kept cached after destroy is reused by the rebuild: only count what came back
        const size_t back = fr > fr1 + dummy ? fr - fr1 - dummy : 0;
        size_t margin = 64ull << 20;
        if (getenv("Q35_KV_RESERVE_MB")) margin = (size_t)atoi(getenv("Q35_KV_RESERVE_MB")) << 20;
        // the driver may keep freed graph memory cached; the rebuild reuses that first
        const size_t cached = graphs_all > back ? graphs_all - back : 0;
        const size_t need = (graphs_need > cached ? graphs_need - cached : 0) + margin;
        const size_t graphs = graphs_need;
        size_t pages = fr > need ? (fr - need) / per_page : 0;
        pages = std::min(pages, (size_t)B * E->maxp);
        if (pages < (size_t)B) { fprintf(stderr, "not enough VRAM for the KV cache\n"); return nullptr; }
        alloc_pool(pages);
        E->tbl_dirty = true;
        if (getenv("Q35_VERBOSE"))
            fprintf(stderr, "graphs use %.0f MiB; KV pool: %d pages = %d tokens (%.2f GiB)\n", graphs / 1048576.0,
                    E->kv_pages, E->kv_pages * KV_PAGE, pages * per_page / 1073741824.0);
    }
    }
    if (getenv("Q35_VERBOSE")) {
        size_t fr, tot;
        CK(cudaMemGetInfo(&fr, &tot));
        fprintf(stderr, "VRAM after setup: engine %.2f GiB, device free %.0f MiB\n", E->vram / 1073741824.0,
                fr / 1048576.0);
    }
    return E;
}

void q35_destroy(void* h) {
    Engine* E = (Engine*)h;
    if (!E) return;
    cudaStreamSynchronize(E->stream);
    destroy_graphs(E);
    cudaFree(E->logits); cudaFree(E->scratch);
    cudaFree(E->d_temp); cudaFree(E->d_topp); cudaFree(E->d_topk); cudaFree(E->d_seed);
    cudaFreeHost(E->h_temp); cudaFreeHost(E->h_topp); cudaFreeHost(E->h_topk); cudaFreeHost(E->h_seed);
    if (E->h_weights) cudaFreeHost(E->h_weights); else cudaFree(E->d_weights);
    cudaFreeHost(E->h_embed);
    cudaFree(E->xres); cudaFree(E->X4); cudaFree(E->X12); cudaFree(E->P);
    cudaFree(E->conv_out); cudaFree(E->conv_state); cudaFree(E->ssm_state); cudaFree(E->qbuf);
    cudaFree(E->kcache); cudaFree(E->vcache); cudaFree(E->cand);
    if (E->ksc) { cudaFree(E->ksc); cudaFree(E->vsc); }
    cudaFree(E->d_tok); cudaFree(E->d_pos); cudaFree(E->d_out);
    cudaFree(E->d_ptok); cudaFree(E->d_ppos); cudaFreeHost(E->h_pbuf);
    cudaFree(E->d_tbl); cudaFreeHost(E->h_tbl);
    cudaFreeHost(E->h_tok); cudaFreeHost(E->h_pos); cudaFreeHost(E->h_out);
    if (E->d_dbg) cudaFree(E->d_dbg);
    cudaStreamDestroy(E->stream);
    delete E;
}

static void free_slot_pages(Engine* E, int slot) {
    for (int i = 0; i < E->maxp; ++i) {
        int& p = E->h_tbl[slot * E->maxp + i];
        if (p >= 0) { E->free_pages.push_back(p); p = -1; E->tbl_dirty = true; }
    }
}

// Make sure positions [0, last_pos] of a slot have pages. Returns false if the pool is exhausted.
static bool ensure_pages(Engine* E, int slot, int last_pos) {
    for (int i = 0; i <= last_pos / KV_PAGE; ++i) {
        int& p = E->h_tbl[slot * E->maxp + i];
        if (p >= 0) continue;
        if (E->free_pages.empty()) return false;
        p = E->free_pages.back();
        E->free_pages.pop_back();
        E->tbl_dirty = true;
    }
    return true;
}

static void upload_tbl(Engine* E) {
    if (!E->tbl_dirty) return;
    // unmapped entries (-1) are never read (only positions < L are); stage them as page 0
    const size_t n = (size_t)E->B * E->maxp;
    int* stage = E->h_tbl + n;
    for (size_t i = 0; i < n; ++i) stage[i] = E->h_tbl[i] < 0 ? 0 : E->h_tbl[i];
    CK(cudaMemcpyAsync(E->d_tbl, stage, n * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    E->tbl_dirty = false;
}

}  // extern "C"
namespace {
bool ensure_pages_ext(Engine* E, int slot, int last_pos) { return ensure_pages(E, slot, last_pos); }
void upload_tbl_ext(Engine* E) { upload_tbl(E); }
void reset_all_slots(Engine* E) {
    for (int b = 0; b < E->B; ++b) free_slot_pages(E, b);
    CK(cudaMemsetAsync(E->ssm_state, 0, (size_t)E->B * NSSM * 32 * 16384 * 2, E->stream));
    CK(cudaMemsetAsync(E->conv_state, 0, (size_t)E->B * NSSM * 3 * CONV_CH * 4, E->stream));
    if (E->has_mtp) {
        CK(cudaMemsetAsync(E->d_acc, 0, E->B * sizeof(int), E->stream));
        CK(cudaMemsetAsync(E->d_pend, 0, E->B * sizeof(int), E->stream));
        E->pend_host = false;
    }
    CK(cudaStreamSynchronize(E->stream));
}
}  // namespace
extern "C" {

int q35_kv_free_tokens(void* h) { return (int)((Engine*)h)->free_pages.size() * KV_PAGE; }
int q35_kv_total_tokens(void* h) { return ((Engine*)h)->kv_pages * KV_PAGE; }

void q35_reset_slot(void* h, int slot) {
    Engine* E = (Engine*)h;
    free_slot_pages(E, slot);
    CK(cudaMemsetAsync(E->ssm_state + (size_t)slot * NSSM * 32 * 16384, 0, (size_t)NSSM * 32 * 16384 * 2, E->stream));
    CK(cudaMemsetAsync(E->conv_state + (size_t)slot * NSSM * 3 * CONV_CH, 0, (size_t)NSSM * 3 * CONV_CH * 4, E->stream));
    if (E->has_mtp) {
        CK(cudaMemsetAsync(E->d_acc + slot, 0, sizeof(int), E->stream));
        CK(cudaMemsetAsync(E->d_pend + slot, 0, sizeof(int), E->stream));
    }
    CK(cudaStreamSynchronize(E->stream));
}

// Returns 0, or -(slot + 1) for the first slot whose position is out of range or has no KV pages left.
static int upload(Engine* E, const int* tok, const int* pos, int n = -1) {
    if (n < 0) n = E->B;
    for (int b = 0; b < n; ++b) {
        if (pos[b] < 0 || pos[b] >= E->ctx) return -(b + 1);
        if (!ensure_pages(E, b, pos[b])) return -(b + 1);
    }
    memcpy(E->h_tok, tok, E->B * sizeof(int));
    memcpy(E->h_pos, pos, E->B * sizeof(int));
    CK(cudaMemcpyAsync(E->d_tok, E->h_tok, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    CK(cudaMemcpyAsync(E->d_pos, E->h_pos, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    upload_tbl(E);
    return 0;
}

static bool upload_sampling(Engine* E, int n = -1) {
    if (n < 0) n = E->B;
    if (E->samp_dirty) {
        CK(cudaMemcpyAsync(E->d_temp, E->h_temp, E->B * sizeof(float), cudaMemcpyHostToDevice, E->stream));
        CK(cudaMemcpyAsync(E->d_topp, E->h_topp, E->B * sizeof(float), cudaMemcpyHostToDevice, E->stream));
        CK(cudaMemcpyAsync(E->d_topk, E->h_topk, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
        CK(cudaMemcpyAsync(E->d_seed, E->h_seed, E->B * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                           E->stream));
        E->samp_dirty = false;
    }
    for (int b = 0; b < n; ++b)
        if (E->h_temp[b] > 0.f) return true;
    return false;
}

void q35_set_sampling(void* h, int slot, float temperature, int top_k, float top_p, unsigned long long seed) {
    Engine* E = (Engine*)h;
    if (slot < 0 || slot >= E->B) return;
    E->h_temp[slot] = temperature;
    E->h_topk[slot] = top_k;
    E->h_topp[slot] = (top_p > 0.f && top_p < 1.f) ? top_p : 1.f;
    E->h_seed[slot] = seed;
    E->samp_dirty = true;
}

// Decode step for slots [0, n) only (n rounded up to a captured bucket); other slots are untouched.
// tok/pos/out have B entries; only the first bucket entries are read / written.
int q35_step_n(void* h, int n, const int* tok, const int* pos, int* out) {
    Engine* E = (Engine*)h;
    size_t bi = 0;
    while (bi + 1 < E->buckets.size() && E->buckets[bi] < n) ++bi;
    const int nb = E->buckets[bi];
    const int rc = upload(E, tok, pos, nb);
    if (rc) return rc;
    const bool sample = upload_sampling(E, nb);
    CK(cudaGraphLaunch(sample ? E->bgraph_sample[bi] : E->bgraph[bi], E->stream));
    CK(cudaMemcpyAsync(E->h_out, E->d_out, nb * sizeof(int), cudaMemcpyDeviceToHost, E->stream));
    CK(cudaStreamSynchronize(E->stream));
    memcpy(out, E->h_out, nb * sizeof(int));
    return 0;
}

int q35_step(void* h, const int* tok, const int* pos, int* out) { return q35_step_n(h, ((Engine*)h)->B, tok, pos, out); }

// Speculative decode round for slots [0, n) (n rounded up to a bucket).  k < 0: choose k automatically.
// Emits out_cnt[b] (1..k+1) tokens per slot into out_tok[b * Q35_RMAX ...]; the last one is the next input token
// at position pos[b] + out_cnt[b].  Returns 0, or -(slot + 1) if a slot is out of KV pages / context.
int q35_spec_step(void* h, int n, const int* tok, const int* pos, int kreq, int* out_tok, int* out_cnt) {
    Engine* E = (Engine*)h;
    size_t bi = 0;
    while (bi + 1 < E->buckets.size() && E->buckets[bi] < n) ++bi;
    const int nb = E->buckets[bi];
    int k = 0;
    if (E->has_mtp) k = kreq >= 0 ? std::min(kreq, E->kmax[bi]) : choose_k(E, (int)bi);
    if (k > 0)
        for (int b = 0; b < nb; ++b)
            if (pos[b] + k >= E->ctx || !ensure_pages(E, b, pos[b] + k)) { k = 0; break; }
    E->last_k = k;
    if (k == 0) {
        const int rc = q35_step_n(h, n, tok, pos, E->h_out);
        if (rc) return rc;
        for (int b = 0; b < nb; ++b) { out_tok[b * RMAX] = E->h_out[b]; out_cnt[b] = 1; }
        return 0;
    }
    const int rc = upload(E, tok, pos, nb);
    if (rc) return rc;
    const bool sample = upload_sampling(E, nb);
    cudaGraphExec_t sg = get_spec_graph(E, (int)bi, k, sample ? 1 : 0);
    if (!sg) {  // could not build the round graph (memory): plain step instead
        E->last_k = 0;
        const int rc2 = q35_step_n(h, n, tok, pos, E->h_out);
        if (rc2) return rc2;
        for (int b = 0; b < nb; ++b) { out_tok[b * RMAX] = E->h_out[b]; out_cnt[b] = 1; }
        return 0;
    }
    if (E->pend_host && E->rprev_host != k + 1) flush_pending(E);
    CK(cudaGraphLaunch(sg, E->stream));
    E->pend_host = true;
    E->rprev_host = k + 1;
    CK(cudaMemcpyAsync(E->h_vout, E->d_vout, (size_t)nb * RMAX * sizeof(int), cudaMemcpyDeviceToHost, E->stream));
    CK(cudaMemcpyAsync(E->h_acc, E->d_acc, nb * sizeof(int), cudaMemcpyDeviceToHost, E->stream));
    CK(cudaStreamSynchronize(E->stream));
    const int na = std::min(n, nb);
    int reach[RMAX] = {0}, hit[RMAX] = {0};
    for (int b = 0; b < nb; ++b) {
        const int a = E->h_acc[b];
        out_cnt[b] = a + 1;
        for (int i = 0; i <= a; ++i) out_tok[b * RMAX + i] = E->h_vout[b * RMAX + i];
        if (b < na)
            for (int j = 0; j < k && j <= a; ++j) { reach[j]++; hit[j] += (a > j); }
    }
    for (int j = 0; j < k; ++j)
        if (reach[j]) {
            const float w = std::min(0.5f, 0.02f * reach[j]);
            E->alpha[j] = (1.f - w) * E->alpha[j] + w * ((float)hit[j] / reach[j]);
        }
    E->spec_rounds++;
    for (int b = 0; b < na; ++b) E->spec_tokens += out_cnt[b];
    return 0;
}

// Eager profile of one decode step (k = 0) or speculative round (k > 0) for slots [0, n): prints ms per section.
void q35_profile(void* h, int n, int k, int sample) {
    Engine* E = (Engine*)h;
    for (int b = 0; b < E->B; ++b) {
        ensure_pages(E, b, 300 + RMAX);
        E->h_tok[b] = 100;
        E->h_pos[b] = 300;
    }
    upload_tbl(E);
    CK(cudaMemcpyAsync(E->d_tok, E->h_tok, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    CK(cudaMemcpyAsync(E->d_pos, E->h_pos, E->B * sizeof(int), cudaMemcpyHostToDevice, E->stream));
    for (int rep = 0; rep < 3; ++rep) {
        Prof P;
        CK(cudaStreamSynchronize(E->stream));
        g_prof = &P;
        PROF(E->stream, "start");
        if (k > 0) enqueue_spec(*E, n, k, sample != 0);
        else enqueue_step(*E, nullptr, sample != 0, n);
        g_prof = nullptr;
        CK(cudaStreamSynchronize(E->stream));
        if (rep < 2) { for (auto& e : P.ev) cudaEventDestroy(e.second); continue; }
        std::vector<std::pair<std::string, float>> acc;
        float total = 0.f;
        for (size_t i = 1; i < P.ev.size(); ++i) {
            float ms;
            CK(cudaEventElapsedTime(&ms, P.ev[i - 1].second, P.ev[i].second));
            total += ms;
            auto it = std::find_if(acc.begin(), acc.end(), [&](auto& x) { return x.first == P.ev[i].first; });
            if (it == acc.end()) acc.push_back({P.ev[i].first, ms}); else it->second += ms;
        }
        std::sort(acc.begin(), acc.end(), [](auto& a, auto& b) { return a.second > b.second; });
        printf("profile n=%d k=%d: total %.2f ms (eager)\n", n, k, total);
        for (auto& a : acc) printf("  %-24s %7.2f ms  %5.1f%%\n", a.first.c_str(), a.second, 100.f * a.second / total);
        fflush(stdout);
        for (auto& e : P.ev) cudaEventDestroy(e.second);
    }
    reset_all_slots(E);
}

// Info: has_mtp, last k, acceptance estimates (alpha[0..3]), plan (best k) per bucket size.
int q35_spec_info(void* h, float* alpha, int* last_k) {
    Engine* E = (Engine*)h;
    if (alpha) for (int j = 0; j < RMAX - 1; ++j) alpha[j] = E->alpha[j];
    if (last_k) *last_k = E->last_k;
    return E->has_mtp ? 1 : 0;
}

// Process prompt tokens [start_pos, start_pos + n) of one slot in chunks of 64 rows.
// Returns the greedy next token after the last prompt token.
int q35_prefill_ex(void* h, int slot, const int* tokens, int n, int start_pos, float* logits_out) {
    Engine* E = (Engine*)h;
    if (slot < 0 || slot >= E->B || n <= 0 || start_pos < 0 || start_pos + n > E->ctx) {
        fprintf(stderr, "q35_prefill: bad args slot=%d n=%d start=%d ctx=%d\n", slot, n, start_pos, E->ctx);
        return -1;
    }
    if (!ensure_pages(E, slot, start_pos + n - 1)) return -2;
    upload_tbl(E);
    int* ht = E->h_pbuf;
    int* hp = E->h_pbuf + PRE_ROWS;
    int* ho = E->h_pbuf + 2 * PRE_ROWS;
    for (int off = 0; off < n; off += PRE_ROWS) {
        const int cnt = std::min(PRE_ROWS, n - off);
        CK(cudaStreamSynchronize(E->stream));  // host staging buffer reuse
        for (int i = 0; i < cnt; ++i) {
            ht[i] = tokens[off + i];
            hp[i] = start_pos + off + i;
        }
        CK(cudaMemcpyAsync(E->d_ptok, ht, cnt * sizeof(int), cudaMemcpyHostToDevice, E->stream));
        CK(cudaMemcpyAsync(E->d_ppos, hp, cnt * sizeof(int), cudaMemcpyHostToDevice, E->stream));
        upload_sampling(E);
        E->fa_Lmax = start_pos + off + cnt;  // keys 0 .. last row of this chunk
        enqueue_pass(*E, E->d_ptok, E->d_ppos, cnt, (cnt + 15) / 16, slot, nullptr, logits_out ? cnt : 1);
        if (logits_out)
            CK(cudaMemcpyAsync(logits_out + (size_t)off * VOCAB, E->logits, (size_t)cnt * VOCAB * sizeof(float),
                               cudaMemcpyDeviceToHost, E->stream));
        if (off + cnt >= n)
            CK(cudaMemcpyAsync(ho, E->d_out + cnt - 1, sizeof(int), cudaMemcpyDeviceToHost, E->stream));
        if (E->has_mtp) {
            // draft-head KV over the prompt: row i = (token i+1, hidden i); the last prompt row waits for the
            // first decode token and is done by the first speculative round (hidden kept in vhid row 0).
            int* mt_ = E->h_pbuf + 3 * PRE_ROWS;
            int* mp_ = E->h_pbuf + 4 * PRE_ROWS;
            for (int i = 0; i < cnt; ++i) {
                const int g = off + i;
                mt_[i] = g + 1 < n ? tokens[g + 1] : 0;
                mp_[i] = g + 1 < n ? start_pos + g : -1;
            }
            CK(cudaMemcpyAsync(E->d_phid, E->X4, (size_t)cnt * HID * 2, cudaMemcpyDeviceToDevice, E->stream));
            CK(cudaMemcpyAsync(E->d_mtok, mt_, cnt * sizeof(int), cudaMemcpyHostToDevice, E->stream));
            CK(cudaMemcpyAsync(E->d_mpos, mp_, cnt * sizeof(int), cudaMemcpyHostToDevice, E->stream));
            enqueue_mtp(*E, E->d_mtok, E->d_phid, nullptr, E->d_mpos, cnt, (cnt + 15) / 16, slot, 1, false);
            if (off + cnt >= n) {
                CK(cudaMemcpyAsync(E->d_vhid + (size_t)slot * RMAX * HID, E->d_phid + (size_t)(cnt - 1) * HID,
                                   HID * 2, cudaMemcpyDeviceToDevice, E->stream));
                CK(cudaMemsetAsync(E->d_acc + slot, 0, sizeof(int), E->stream));
            }
        }
        E->fa_Lmax = 0;
    }
    CK(cudaStreamSynchronize(E->stream));
    return ho[0];
}

int q35_prefill(void* h, int slot, const int* tokens, int n, int start_pos) {
    return q35_prefill_ex(h, slot, tokens, n, start_pos, nullptr);
}

void q35_step_debug(void* h, const int* tok, const int* pos, int* out, float* hidden) {
    Engine* E = (Engine*)h;
    if (!E->d_dbg) CK(cudaMalloc(&E->d_dbg, (size_t)NLAYER * E->B * HID * 4));
    upload(E, tok, pos);
    enqueue_step(*E, E->d_dbg);
    CK(cudaMemcpyAsync(E->h_out, E->d_out, E->B * sizeof(int), cudaMemcpyDeviceToHost, E->stream));
    CK(cudaStreamSynchronize(E->stream));
    memcpy(out, E->h_out, E->B * sizeof(int));
    if (hidden) CK(cudaMemcpy(hidden, E->d_dbg, (size_t)NLAYER * E->B * HID * 4, cudaMemcpyDeviceToHost));
}

float q35_bench(void* h, int iters) {
    Engine* E = (Engine*)h;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    cudaGraphExec_t gx = upload_sampling(E) ? E->graph_sample : E->graph;
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(gx, E->stream));
    CK(cudaEventRecord(a, E->stream));
    for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(gx, E->stream));
    CK(cudaEventRecord(b, E->stream));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

size_t q35_vram(void* h) { return ((Engine*)h)->vram; }
int q35_batch(void* h) { return ((Engine*)h)->B; }

}  // extern "C"

// ---- microbenchmark: one W4G32 GEMM with random weights (returns GB/s of weight traffic) ----
extern "C" float q35_gemm_bench(int N, int K, int B, int iters, float* ms_out) {
    Engine E;
    E.B = B; E.MT = (B + 15) / 16; E.Mp = E.MT * 16; E.ctx = 1;
    CK(cudaStreamCreate(&E.stream));
    init_slots();
    const size_t nq = (size_t)N * K / 2, ns = (size_t)N * K / 32 * 2, nd = (size_t)N * K / 256 * 4;
    const size_t wb = nq + ns + nd;
    const int ncopy = (int)std::max<size_t>(1, std::min<size_t>(8, (96ull << 20) / wb + 1));
    char* w;
    CK(cudaMalloc(&w, wb * ncopy));
    CK(cudaMemset(w, 0x11, wb * ncopy));
    const int bfmt = getenv("Q35_FMT") ? atoi(getenv("Q35_FMT")) : 4;
    void* hpbuf = nullptr;
    if (bfmt != 4) {
        CK(cudaMalloc(&hpbuf, (size_t)N * K / 32 * 32 / 4 * (bfmt == 6 ? 8 : 4) / 8 * 8));
        CK(cudaMemset(hpbuf, 0x5a, (size_t)N * K / 32 * 32 / 4 * (bfmt == 6 ? 8 : 4) / 8 * 8));
    }
    std::vector<Mat> mats;
    for (int i = 0; i < ncopy; ++i) {
        char* p = w + (size_t)i * wb;
        Mat m;
        m.qw = (const uint4*)p; m.sm = (const uint4*)(p + nq); m.dd = (const uint4*)(p + nq + ns);
        m.N = N; m.K = K; m.nseg = 1; m.seg_end[0] = N / 32; m.fmt[0] = bfmt; m.hp[0] = hpbuf;
        mats.push_back(m);
    }
    __half* X;
    CK(cudaMalloc(&X, (size_t)E.Mp * K * 2));
    CK(cudaMemset(X, 0, (size_t)E.Mp * K * 2));
    CK(cudaMalloc(&E.P, (size_t)16 * E.Mp * N * 4));
    CK(cudaMalloc(&E.cand, (size_t)E.Mp * (N / 32) * 8));
    const bool am = getenv("Q35_ARGMAX") != nullptr;
    for (int i = 0; i < 3; ++i) launch_gemm(E, X, mats[i % ncopy], E.MT, am);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, E.stream);
    for (int i = 0; i < iters; ++i) launch_gemm(E, X, mats[i % ncopy], E.MT, am);
    cudaEventRecord(b, E.stream);
    CK(cudaEventSynchronize(b));
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    ms /= iters;
    if (ms_out) *ms_out = ms;
    cudaFree(w); cudaFree(X); cudaFree(E.P); cudaFree(E.cand);
    if (hpbuf) cudaFree(hpbuf);
    cudaStreamDestroy(E.stream);
    E.stream = nullptr;
    return wb / (ms * 1e6f);
}
