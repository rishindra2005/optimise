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

// Specialized 64-row LM Head Tile Argmax Kernel (Campaign 10)
template <int M_ROWS = 64>
__global__ void __launch_bounds__(256, 2) w4a16_lm_head_quad_tile_argmax_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M_ROWS, K=4096]
    const uint4* __restrict__ W_q4,               // [K / 64, N / 128, 256] standard 128-col layout
    const __nv_bfloat16* __restrict__ scales,     // optional
    const __nv_bfloat16* __restrict__ mins,       // optional
    ArgmaxCandidate* __restrict__ block_cands,    // [M_ROWS, 388] candidate pairs
    int M, int K, int N,
    int num_blocks) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128; // 1940 tiles
    int w_tile_stride = n_tiles * 256;

    __shared__ __align__(128) __nv_bfloat16 sA[2][M_ROWS][72];
    __shared__ __align__(128) uint4 sW[2][256];
    __shared__ float s_warp_max[M_ROWS][8];
    __shared__ int32_t s_warp_id[M_ROWS][8];
    __shared__ float s_run_max[M_ROWS];
    __shared__ int32_t s_run_id[M_ROWS];

    if (tid < M_ROWS) {
        s_run_max[tid] = -1e20f;
        s_run_id[tid]  = -1;
    }
    __syncthreads();

    uint32_t shift = 4 * (lane_id % 4);
    int row_in_warp = lane_id / 4; // 0..7

    for (int tile_n = blockIdx.x; tile_n < n_tiles; tile_n += gridDim.x) {
        int n_base = tile_n * 128;

        float c0[4][4] = {{0.0f}};
        float c1[4][4] = {{0.0f}};

        int smem_buf = 0;

        // Preload first K=64 tile into shared memory buffer 0 via hardware cp.async.cg DMA
        const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n * 256 + tid];
        cp_async_cg_16(&sW[0][tid], w_src);

        #pragma unroll
        for (int load_i = 0; load_i < M_ROWS / 32; ++load_i) {
            int load_idx = tid + load_i * 256;
            int a_r = load_idx / 8;
            int a_c = (load_idx % 8) * 8;
            if (a_r < M_ROWS && a_c < K) {
                cp_async_cg_16(&sA[0][a_r][a_c], &A[a_r * K + a_c]);
            }
        }

        cp_async_commit_group();
        cp_async_wait_group_0();
        __syncthreads();

        for (int k_idx = 0; k_idx < K; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            if (next_k < K) {
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async_cg_16(&sW[next_smem_buf][tid], next_w_src);

                #pragma unroll
                for (int load_i = 0; load_i < M_ROWS / 32; ++load_i) {
                    int load_idx = tid + load_i * 256;
                    int a_r = load_idx / 8;
                    int a_c = (load_idx % 8) * 8;
                    if (a_r < M_ROWS && (next_k + a_c) < K) {
                        cp_async_cg_16(&sA[next_smem_buf][a_r][a_c], &A[a_r * K + (next_k + a_c)]);
                    }
                }

                cp_async_commit_group();
            }

            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                int w_base = k_sub_idx * 64 + warp_id * 8;
                int b_col_idx = lane_id / 4;

                uint4 w_vec0 = sW[smem_buf][w_base + (b_col_idx / 4)];
                uint4 w_vec1 = sW[smem_buf][w_base + 2 + (b_col_idx / 4)];

                uint32_t raw_b0 = (b_col_idx % 4 == 0) ? w_vec0.x : ((b_col_idx % 4 == 1) ? w_vec0.y : ((b_col_idx % 4 == 2) ? w_vec0.z : w_vec0.w));
                uint32_t raw_b1 = (b_col_idx % 4 == 0) ? w_vec1.x : ((b_col_idx % 4 == 1) ? w_vec1.y : ((b_col_idx % 4 == 2) ? w_vec1.z : w_vec1.w));

                __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                uint32_t b_frag0[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};

                uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
                uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

                uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
                uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

                __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};

                #pragma unroll
                for (int m = 0; m < M_ROWS / 16; ++m) {
                    int a_r0 = m * 16 + (lane_id / 4);
                    int a_r1 = a_r0 + 8;
                    uint32_t a_frag[4] = {
                        *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]),
                        *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]),
                        *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]),
                        *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1])
                    };

                    mma_m16n8k16_bf16(c0[m], a_frag, b_frag0);
                    mma_m16n8k16_bf16(c1[m], a_frag, b_frag1);
                }
            }

            if (next_k < K) {
                cp_async_wait_group_0();
            }
            __syncthreads();
            smem_buf = next_smem_buf;
        }

        // In-Register Tile Argmax Reduction for each m in M_ROWS / 16
        int r_lo = row_in_warp;
        int r_hi = r_lo + 8;
        int id0 = n_base + warp_id * 16 + 2 * (lane_id % 4);
        asm volatile("" : "+r"(id0));

        #pragma unroll
        for (int m = 0; m < M_ROWS / 16; ++m) {
            float max_v_lo = (id0 < N) ? c0[m][0] : -1e20f; int32_t max_id_lo = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0[m][1] > max_v_lo) { max_v_lo = c0[m][1]; max_id_lo = id0 + 1; }
            if (id0 + 8 < N && c1[m][0] > max_v_lo) { max_v_lo = c1[m][0]; max_id_lo = id0 + 8; }
            if (id0 + 9 < N && c1[m][1] > max_v_lo) { max_v_lo = c1[m][1]; max_id_lo = id0 + 9; }

            float max_v_hi = (id0 < N) ? c0[m][2] : -1e20f; int32_t max_id_hi = (id0 < N) ? id0 : -1;
            if (id0 + 1 < N && c0[m][3] > max_v_hi) { max_v_hi = c0[m][3]; max_id_hi = id0 + 1; }
            if (id0 + 8 < N && c1[m][2] > max_v_hi) { max_v_hi = c1[m][2]; max_id_hi = id0 + 8; }
            if (id0 + 9 < N && c1[m][3] > max_v_hi) { max_v_hi = c1[m][3]; max_id_hi = id0 + 9; }

            float ov_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 1);
            int32_t oid_lo1 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 1);
            if (ov_lo1 > max_v_lo) { max_v_lo = ov_lo1; max_id_lo = oid_lo1; }

            float ov_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 1);
            int32_t oid_hi1 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 1);
            if (ov_hi1 > max_v_hi) { max_v_hi = ov_hi1; max_id_hi = oid_hi1; }

            float ov_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_v_lo, 2);
            int32_t oid_lo2 = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, 2);
            if (ov_lo2 > max_v_lo) { max_v_lo = ov_lo2; max_id_lo = oid_lo2; }

            float ov_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_v_hi, 2);
            int32_t oid_hi2 = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, 2);
            if (ov_hi2 > max_v_hi) { max_v_hi = ov_hi2; max_id_hi = oid_hi2; }

            if ((lane_id % 4) == 0) {
                s_warp_max[m * 16 + r_lo][warp_id] = max_v_lo;
                s_warp_id[m * 16 + r_lo][warp_id]  = max_id_lo;
                s_warp_max[m * 16 + r_hi][warp_id] = max_v_hi;
                s_warp_id[m * 16 + r_hi][warp_id]  = max_id_hi;
            }
        }
        __syncthreads();

        // Threads 0..M_ROWS-1 reduce across 8 warps and update persistent running max
        if (tid < M_ROWS) {
            int r = tid;
            float block_max_v = s_warp_max[r][0];
            int32_t block_max_id  = s_warp_id[r][0];

            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_warp_max[r][w] > block_max_v) {
                    block_max_v = s_warp_max[r][w];
                    block_max_id  = s_warp_id[r][w];
                }
            }

            if (block_max_v > s_run_max[r]) {
                s_run_max[r] = block_max_v;
                s_run_id[r]  = block_max_id;
            }
        }
        __syncthreads();
    }

    if (tid < M_ROWS) {
        block_cands[tid * gridDim.x + blockIdx.x] = {s_run_max[tid], s_run_id[tid]};
    }
}

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    int M = 64;
    int K = 4096;
    int N = 248320;

    __nv_bfloat16 *d_A;
    uint4 *d_W;
    ArgmaxCandidate *d_cands;
    int32_t *d_tokens_out;

    CHECK_CUDA(cudaMalloc(&d_A, M * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W, (K / 64) * 1940 * 256 * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_cands, M * 388 * sizeof(ArgmaxCandidate)));
    CHECK_CUDA(cudaMalloc(&d_tokens_out, M * sizeof(int32_t)));

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 5; ++i) {
        w4a16_lm_head_quad_tile_argmax_kernel<64><<<388, 256, 0, stream>>>(
            d_A, d_W, nullptr, nullptr, d_cands, M, K, N, 388);
        final_argmax_reduction_b32_kernel<<<64, 256, 0, stream>>>(
            d_cands, d_tokens_out, 388);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int iters = 20;
    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) {
        w4a16_lm_head_quad_tile_argmax_kernel<64><<<388, 256, 0, stream>>>(
            d_A, d_W, nullptr, nullptr, d_cands, M, K, N, 388);
        final_argmax_reduction_b32_kernel<<<64, 256, 0, stream>>>(
            d_cands, d_tokens_out, 388);
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    ms /= iters;

    printf("Single-pass LM Head Argmax (M=64, N=248320): %.3f ms\n", ms);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_W));
    CHECK_CUDA(cudaFree(d_cands));
    CHECK_CUDA(cudaFree(d_tokens_out));
    CHECK_CUDA(cudaStreamDestroy(stream));
    return 0;
}
