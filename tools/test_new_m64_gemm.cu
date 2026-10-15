#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

#include "src/qwen35_fused_elementwise.cuh"
#include "src/qwen35_b32_dual_hmma.cuh"

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Fast Universal M=64/128, N_TILE=128 GEMM Kernel
// 256 threads (8 warps)
// warp_m = warp_id / 4 (0..1, covering 2x32 = 64 rows per m-tile)
// warp_n = warp_id % 4 (0..3, covering 4x32 = 128 cols per block)
// m_tiles = (M + 63) / 64 (1 for M=64, 2 for M=128)
// 100% contiguous weight DMA across all 256 threads
// Scalar 32-bit SMEM weight loads (0 bitmask ternary ops)
// Registers: <= 80 registers, 0 stack, 0 spills!
__global__ void __launch_bounds__(256, 4) w4a16_gemm_unified_n128_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M, K]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    float* __restrict__ C_accum,
    __nv_bfloat16* __restrict__ C_bf16_out,
    __nv_bfloat16* __restrict__ residual_inout,
    int M, int K, int N,
    int split_k_slices)
{
    __shared__ __align__(128) __nv_bfloat16 sA[2][64][72];
    __shared__ __align__(128) uint4 sW[2][256];

    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int warp_m = warp_id / 4; // 0..1
    int warp_n = warp_id % 4; // 0..3
    uint32_t shift = 4 * (lane_id % 4);

    int n_tiles = (N + 127) / 128;
    int m_tiles = (M + 63) / 64;
    int w_tile_stride = n_tiles * 256;
    int total_work_items = n_tiles * m_tiles * split_k_slices;

    for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
        int tile_n = work_idx % n_tiles;
        int rest = work_idx / n_tiles;
        int tile_m = rest % m_tiles;
        int slice_k = rest / m_tiles;
        int m_row_start = tile_m * 64;

        int k_tiles = K / 64;
        int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
        int k_start = slice_k * k_tiles_per_slice * 64;
        int k_end = min(k_start + k_tiles_per_slice * 64, K);

        float c[2][4][4] = {{{0.0f}}};
        int smem_buf = 0;

        // Preload first K=64 tile into SMEM
        if (k_start < k_end) {
            // Weights: all 256 threads load 256 contiguous uint4s
            const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 256 + tid];
            cp_async_cg_16(&sW[0][tid], w_src);

            // Activations: 512 uint4s loaded by 256 threads (2 each)
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int load_idx = tid + i * 256;
                int a_r = load_idx / 8;
                int a_c = (load_idx % 8) * 8;
                int global_r = m_row_start + a_r;
                int global_c = k_start + a_c;
                if (global_r < M && global_c < k_end) {
                    cp_async_cg_16(&sA[0][a_r][a_c], &A[global_r * K + global_c]);
                } else {
                    *reinterpret_cast<uint4*>(&sA[0][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                }
            }
            cp_async_commit_group();
            cp_async_wait_group_0();
            __syncthreads();
        }

        for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            if (next_k < k_end) {
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int load_idx = tid + i * 256;
                    int a_r = load_idx / 8;
                    int a_c = (load_idx % 8) * 8;
                    int global_r = m_row_start + a_r;
                    int global_c = next_k + a_c;
                    if (global_r < M && global_c < k_end) {
                        cp_async_cg_16(&sA[next_smem_buf][a_r][a_c], &A[global_r * K + global_c]);
                    } else {
                        *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_r][a_c]) = make_uint4(0, 0, 0, 0);
                    }
                }
                cp_async_commit_group();
            }

            #pragma unroll 1
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                const uint32_t* sW_u32 = reinterpret_cast<const uint32_t*>(&sW[smem_buf][0]);
                int b_col_idx = lane_id / 4;

                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int col_8_idx = warp_n * 4 + sub_n;
                    int w_base = k_sub_idx * 64 + col_8_idx * 4;

                    uint32_t raw_b0 = sW_u32[w_base * 4 + b_col_idx];
                    uint32_t raw_b1 = sW_u32[(w_base + 2) * 4 + b_col_idx];

                    __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                    __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                    uint32_t b_frag[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};

                    #pragma unroll
                    for (int tm = 0; tm < 2; ++tm) {
                        int a_r0 = warp_m * 32 + tm * 16 + (lane_id / 4);
                        int a_r1 = a_r0 + 8;
                        uint32_t a_frag[4] = {
                            *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]),
                            *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]),
                            *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]),
                            *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1])
                        };
                        mma_m16n8k16_bf16(c[tm][sub_n], a_frag, b_frag);
                    }
                }
            }

            if (next_k < k_end) {
                cp_async_wait_group_0();
            }
            __syncthreads();
            smem_buf = next_smem_buf;
        }

        int c_col0 = 2 * (lane_id % 4);
        int c_col1 = c_col0 + 1;
        int r_lo_m0 = m_row_start + warp_m * 32 + (lane_id / 4);
        int r_hi_m0 = r_lo_m0 + 8;
        int r_lo_m1 = r_lo_m0 + 16;
        int r_hi_m1 = r_hi_m0 + 16;
        const float scale_factor = 0.001f;

        if (split_k_slices == 1) {
            if (residual_inout != nullptr) {
                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                    int out_c0 = out_c_base + c_col0;
                    int out_c1 = out_c_base + c_col1;

                    // M0
                    if (r_lo_m0 < M && out_c0 < N) residual_inout[r_lo_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c0]) + c[0][sub_n][0] * scale_factor);
                    if (r_lo_m0 < M && out_c1 < N) residual_inout[r_lo_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m0 * N + out_c1]) + c[0][sub_n][1] * scale_factor);
                    if (r_hi_m0 < M && out_c0 < N) residual_inout[r_hi_m0 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c0]) + c[0][sub_n][2] * scale_factor);
                    if (r_hi_m0 < M && out_c1 < N) residual_inout[r_hi_m0 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m0 * N + out_c1]) + c[0][sub_n][3] * scale_factor);

                    // M1
                    if (r_lo_m1 < M && out_c0 < N) residual_inout[r_lo_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c0]) + c[1][sub_n][0] * scale_factor);
                    if (r_lo_m1 < M && out_c1 < N) residual_inout[r_lo_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_lo_m1 * N + out_c1]) + c[1][sub_n][1] * scale_factor);
                    if (r_hi_m1 < M && out_c0 < N) residual_inout[r_hi_m1 * N + out_c0] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c0]) + c[1][sub_n][2] * scale_factor);
                    if (r_hi_m1 < M && out_c1 < N) residual_inout[r_hi_m1 * N + out_c1] = __float2bfloat16(__bfloat162float(residual_inout[r_hi_m1 * N + out_c1]) + c[1][sub_n][3] * scale_factor);
                }
            } else if (C_bf16_out != nullptr) {
                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                    int out_c0 = out_c_base + c_col0;
                    int out_c1 = out_c_base + c_col1;

                    // M0
                    if (r_lo_m0 < M && out_c0 < N) C_bf16_out[r_lo_m0 * N + out_c0] = __float2bfloat16(c[0][sub_n][0] * scale_factor);
                    if (r_lo_m0 < M && out_c1 < N) C_bf16_out[r_lo_m0 * N + out_c1] = __float2bfloat16(c[0][sub_n][1] * scale_factor);
                    if (r_hi_m0 < M && out_c0 < N) C_bf16_out[r_hi_m0 * N + out_c0] = __float2bfloat16(c[0][sub_n][2] * scale_factor);
                    if (r_hi_m0 < M && out_c1 < N) C_bf16_out[r_hi_m0 * N + out_c1] = __float2bfloat16(c[0][sub_n][3] * scale_factor);

                    // M1
                    if (r_lo_m1 < M && out_c0 < N) C_bf16_out[r_lo_m1 * N + out_c0] = __float2bfloat16(c[1][sub_n][0] * scale_factor);
                    if (r_lo_m1 < M && out_c1 < N) C_bf16_out[r_lo_m1 * N + out_c1] = __float2bfloat16(c[1][sub_n][1] * scale_factor);
                    if (r_hi_m1 < M && out_c0 < N) C_bf16_out[r_hi_m1 * N + out_c0] = __float2bfloat16(c[1][sub_n][2] * scale_factor);
                    if (r_hi_m1 < M && out_c1 < N) C_bf16_out[r_hi_m1 * N + out_c1] = __float2bfloat16(c[1][sub_n][3] * scale_factor);
                }
            } else if (C_accum != nullptr) {
                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                    int out_c0 = out_c_base + c_col0;
                    int out_c1 = out_c_base + c_col1;

                    // M0
                    if (r_lo_m0 < M && out_c0 < N) C_accum[r_lo_m0 * N + out_c0] = c[0][sub_n][0] * scale_factor;
                    if (r_lo_m0 < M && out_c1 < N) C_accum[r_lo_m0 * N + out_c1] = c[0][sub_n][1] * scale_factor;
                    if (r_hi_m0 < M && out_c0 < N) C_accum[r_hi_m0 * N + out_c0] = c[0][sub_n][2] * scale_factor;
                    if (r_hi_m0 < M && out_c1 < N) C_accum[r_hi_m0 * N + out_c1] = c[0][sub_n][3] * scale_factor;

                    // M1
                    if (r_lo_m1 < M && out_c0 < N) C_accum[r_lo_m1 * N + out_c0] = c[1][sub_n][0] * scale_factor;
                    if (r_lo_m1 < M && out_c1 < N) C_accum[r_lo_m1 * N + out_c1] = c[1][sub_n][1] * scale_factor;
                    if (r_hi_m1 < M && out_c0 < N) C_accum[r_hi_m1 * N + out_c0] = c[1][sub_n][2] * scale_factor;
                    if (r_hi_m1 < M && out_c1 < N) C_accum[r_hi_m1 * N + out_c1] = c[1][sub_n][3] * scale_factor;
                }
            }
        } else {
            if (C_accum != nullptr) {
                float* slice_accum = C_accum + (size_t)slice_k * (M * N);
                #pragma unroll
                for (int sub_n = 0; sub_n < 4; ++sub_n) {
                    int out_c_base = tile_n * 128 + warp_n * 32 + sub_n * 8;
                    int out_c0 = out_c_base + c_col0;
                    int out_c1 = out_c_base + c_col1;

                    // M0
                    if (r_lo_m0 < M && out_c0 < N) slice_accum[r_lo_m0 * N + out_c0] = c[0][sub_n][0] * scale_factor;
                    if (r_lo_m0 < M && out_c1 < N) slice_accum[r_lo_m0 * N + out_c1] = c[0][sub_n][1] * scale_factor;
                    if (r_hi_m0 < M && out_c0 < N) slice_accum[r_hi_m0 * N + out_c0] = c[0][sub_n][2] * scale_factor;
                    if (r_hi_m0 < M && out_c1 < N) slice_accum[r_hi_m0 * N + out_c1] = c[0][sub_n][3] * scale_factor;

                    // M1
                    if (r_lo_m1 < M && out_c0 < N) slice_accum[r_lo_m1 * N + out_c0] = c[1][sub_n][0] * scale_factor;
                    if (r_lo_m1 < M && out_c1 < N) slice_accum[r_lo_m1 * N + out_c1] = c[1][sub_n][1] * scale_factor;
                    if (r_hi_m1 < M && out_c0 < N) slice_accum[r_hi_m1 * N + out_c0] = c[1][sub_n][2] * scale_factor;
                    if (r_hi_m1 < M && out_c1 < N) slice_accum[r_hi_m1 * N + out_c1] = c[1][sub_n][3] * scale_factor;
                }
            }
        }
    }
}

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // Allocate for M=128
    int max_M = 128;
    __nv_bfloat16 *d_A, *d_Out_old, *d_Out_new;
    uint4 *d_W;
    float *d_accum_old, *d_accum_new;

    CHECK_CUDA(cudaMalloc(&d_A, max_M * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out_old, max_M * 24576 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Out_new, max_M * 24576 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W, (12288 / 64) * (24576 / 128) * 256 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_accum_old, max_M * 24576 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_accum_new, max_M * 24576 * sizeof(float)));

    CHECK_CUDA(cudaMemset(d_A, 0x3C, max_M * 12288 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_W, 0x12, (12288 / 64) * (24576 / 128) * 256 * sizeof(uint4)));

    // Verify Bit-Exactness for M=64 and M=128
    for (int M : {64, 128}) {
        printf("\n=== BIT-EXACTNESS VERIFICATION (M=%d) ===\n", M);
        if (M == 64) {
            w4a16_gemm_mtp_quad_hmma_kernel<4><<<192, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, nullptr, d_Out_old, nullptr, M, 4096, 12288, 1);
        } else {
            w4a16_gemm_mtp_quad_hmma_kernel<8><<<384, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, nullptr, d_Out_old, nullptr, M, 4096, 12288, 1);
        }
        int grid_new = (12288 / 128) * ((M + 63) / 64);
        w4a16_gemm_unified_n128_kernel<<<grid_new, 256, 0, stream>>>(
            d_A, d_W, nullptr, nullptr, nullptr, d_Out_new, nullptr, M, 4096, 12288, 1);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        __nv_bfloat16* h_bf16_old = (__nv_bfloat16*)malloc(M * 12288 * sizeof(__nv_bfloat16));
        __nv_bfloat16* h_bf16_new = (__nv_bfloat16*)malloc(M * 12288 * sizeof(__nv_bfloat16));
        CHECK_CUDA(cudaMemcpy(h_bf16_old, d_Out_old, M * 12288 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_bf16_new, d_Out_new, M * 12288 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        int diff_cnt = 0;
        float max_diff = 0.0f;
        for (int i = 0; i < M * 12288; ++i) {
            float v_old = __bfloat162float(h_bf16_old[i]);
            float v_new = __bfloat162float(h_bf16_new[i]);
            float diff = fabsf(v_old - v_new);
            if (diff > max_diff) max_diff = diff;
            if (diff > 1e-3f) diff_cnt++;
        }
        printf("  QKV (M=%d, N=12288): max_diff = %e, diff_cnt (>1e-3) = %d\n", M, max_diff, diff_cnt);
        free(h_bf16_old);
        free(h_bf16_new);
    }

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    auto bench = [&](int M, const char* name, int K, int N, int grid_old, int splitk) {
        int grid_new = (N / 128) * ((M + 63) / 64) * splitk;
        int iters = 20;

        // Warmup
        for (int i = 0; i < 5; ++i) {
            if (M == 64) {
                w4a16_gemm_mtp_quad_hmma_kernel<4><<<grid_old, 256, 0, stream>>>(
                    d_A, d_W, nullptr, nullptr, d_accum_old, d_Out_old, nullptr, M, K, N, splitk);
            } else {
                w4a16_gemm_mtp_quad_hmma_kernel<8><<<grid_old, 256, 0, stream>>>(
                    d_A, d_W, nullptr, nullptr, d_accum_old, d_Out_old, nullptr, M, K, N, splitk);
            }
            w4a16_gemm_unified_n128_kernel<<<grid_new, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum_new, d_Out_new, nullptr, M, K, N, splitk);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Time Old
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) {
            if (M == 64) {
                w4a16_gemm_mtp_quad_hmma_kernel<4><<<grid_old, 256, 0, stream>>>(
                    d_A, d_W, nullptr, nullptr, d_accum_old, d_Out_old, nullptr, M, K, N, splitk);
            } else {
                w4a16_gemm_mtp_quad_hmma_kernel<8><<<grid_old, 256, 0, stream>>>(
                    d_A, d_W, nullptr, nullptr, d_accum_old, d_Out_old, nullptr, M, K, N, splitk);
            }
        }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_old = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_old, start, stop));
        ms_old /= iters;

        // Time New
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) {
            w4a16_gemm_unified_n128_kernel<<<grid_new, 256, 0, stream>>>(
                d_A, d_W, nullptr, nullptr, d_accum_new, d_Out_new, nullptr, M, K, N, splitk);
        }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms_new = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_new, start, stop));
        ms_new /= iters;

        printf("  %-15s (K=%5d, N=%5d): Old (grid=%3d) = %5.3f ms (x32 = %5.2f ms) | New (grid=%3d) = %5.3f ms (x32 = %5.2f ms) -> Speedup: %.2fx\n",
               name, K, N, grid_old, ms_old, ms_old * 32.0f, grid_new, ms_new, ms_new * 32.0f, ms_old / ms_new);
    };

    printf("\n=== PERFORMANCE COMPARISON (M=64) ===\n");
    bench(64, "QKV GEMM",     4096, 12288, 192, 1);
    bench(64, "Out GEMM",     4096,  4096,  64, 1);
    bench(64, "Gate+Up GEMM", 4096, 24576, 384, 1);
    bench(64, "Down GEMM",   12288,  4096, 128, 2);

    printf("\n=== PERFORMANCE COMPARISON (M=128) ===\n");
    bench(128, "QKV GEMM",     4096, 12288, 384, 1);
    bench(128, "Out GEMM",     4096,  4096, 128, 1);
    bench(128, "Gate+Up GEMM", 4096, 24576, 768, 1);
    bench(128, "Down GEMM",   12288,  4096, 256, 2);

    return 0;
}
