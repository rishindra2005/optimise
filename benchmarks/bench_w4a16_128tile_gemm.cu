#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300;
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased_h, magic_h);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&c)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// -----------------------------------------------------------------------------
// Upgraded 128-column tile W4A16 GEMM with Padded SMEM & Zero Bank Conflicts
// M=16, N_tile=128, K_step=64, 256 threads (8 warps per block)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) w4a16_gemm_128tile_kernel(
    const __nv_bfloat16* __restrict__ A,  // [M=16, K]
    const uint4* __restrict__ W_q4,       // [K / 64, N / 128, 256] packed weights
    float* __restrict__ C_accum,          // [M, N]
    int M, int K, int N,
    int split_k_slices) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128;
    int total_work_items = n_tiles * split_k_slices;

    // Padded sA to eliminate 8-way bank conflicts: [16, 72]
    __shared__ __align__(128) __nv_bfloat16 sA[2][16][72];
    __shared__ __align__(128) uint4 sW[2][256];

    int a_load_row = tid / 8;
    int a_load_col = (tid % 8) * 8;
    uint32_t shift = 4 * (lane_id % 4);

    for (int work_idx = blockIdx.x; work_idx < total_work_items; work_idx += gridDim.x) {
        int tile_n = work_idx % n_tiles;
        int slice_k = work_idx / n_tiles;

        int k_tiles = K / 64;
        int k_tiles_per_slice = (k_tiles + split_k_slices - 1) / split_k_slices;
        int k_start = slice_k * k_tiles_per_slice * 64;
        int k_end = min(k_start + k_tiles_per_slice * 64, K);

        int n_base = tile_n * 128;
        int w_tile_stride = n_tiles * 256;

        float c0[4] = {0.0f};
        float c1[4] = {0.0f};

        int smem_buf = 0;

        // Cooperative load: threads 0..127 load A [16, 64]
        if (tid < 128 && a_load_row < M && (k_start + a_load_col) < K) {
            *reinterpret_cast<uint4*>(&sA[0][a_load_row][a_load_col]) = 
                *reinterpret_cast<const uint4*>(&A[a_load_row * K + (k_start + a_load_col)]);
        }

        // All 256 threads load 256 uint4s (64x128 4-bit tile = 4096 bytes)
        const uint4* w_src = &W_q4[(k_start / 64) * w_tile_stride + tile_n * 256 + tid];
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(sW[0][tid].x), "=r"(sW[0][tid].y), "=r"(sW[0][tid].z), "=r"(sW[0][tid].w)
                     : "l"(w_src));
        __syncthreads();

        for (int k_idx = k_start; k_idx < k_end; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            if (next_k < k_end) {
                if (tid < 128 && a_load_row < M && (next_k + a_load_col) < K) {
                    *reinterpret_cast<uint4*>(&sA[next_smem_buf][a_load_row][a_load_col]) = 
                        *reinterpret_cast<const uint4*>(&A[a_load_row * K + (next_k + a_load_col)]);
                }
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(sW[next_smem_buf][tid].x), "=r"(sW[next_smem_buf][tid].y), 
                               "=r"(sW[next_smem_buf][tid].z), "=r"(sW[next_smem_buf][tid].w)
                             : "l"(next_w_src));
            }

            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;

                // Zero bank conflict loads from sA (direct 32-bit vector load)
                int a_r0 = lane_id / 4;
                int a_r1 = a_r0 + 8;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                uint32_t a_frag[4] = {
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c0]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r0][a_c1]),
                    *reinterpret_cast<const uint32_t*>(&sA[smem_buf][a_r1][a_c1])
                };

                // Each warp handles 16 columns of the 128-column tile:
                int w_base = k_sub_idx * 64 + warp_id * 8;
                int b_col_idx = lane_id / 4;

                uint4 w_vec0 = sW[smem_buf][w_base + (b_col_idx / 4)];
                uint4 w_vec1 = sW[smem_buf][w_base + 2 + (b_col_idx / 4)];

                uint32_t raw_b0 = (b_col_idx % 4 == 0) ? w_vec0.x : ((b_col_idx % 4 == 1) ? w_vec0.y : ((b_col_idx % 4 == 2) ? w_vec0.z : w_vec0.w));
                uint32_t raw_b1 = (b_col_idx % 4 == 0) ? w_vec1.x : ((b_col_idx % 4 == 1) ? w_vec1.y : ((b_col_idx % 4 == 2) ? w_vec1.z : w_vec1.w));

                __nv_bfloat162 b0_v0 = unpack_4bit_bf16_fast(raw_b0 >> shift);
                __nv_bfloat162 b1_v0 = unpack_4bit_bf16_fast(raw_b1 >> shift);
                uint32_t b_frag0[2] = {*reinterpret_cast<uint32_t*>(&b0_v0), *reinterpret_cast<uint32_t*>(&b1_v0)};

                mma_m16n8k16_bf16(c0, a_frag, b_frag0);

                uint4 w_vec2 = sW[smem_buf][w_base + 4 + (b_col_idx / 4)];
                uint4 w_vec3 = sW[smem_buf][w_base + 6 + (b_col_idx / 4)];

                uint32_t raw_b2 = (b_col_idx % 4 == 0) ? w_vec2.x : ((b_col_idx % 4 == 1) ? w_vec2.y : ((b_col_idx % 4 == 2) ? w_vec2.z : w_vec2.w));
                uint32_t raw_b3 = (b_col_idx % 4 == 0) ? w_vec3.x : ((b_col_idx % 4 == 1) ? w_vec3.y : ((b_col_idx % 4 == 2) ? w_vec3.z : w_vec3.w));

                __nv_bfloat162 b0_v1 = unpack_4bit_bf16_fast(raw_b2 >> shift);
                __nv_bfloat162 b1_v1 = unpack_4bit_bf16_fast(raw_b3 >> shift);
                uint32_t b_frag1[2] = {*reinterpret_cast<uint32_t*>(&b0_v1), *reinterpret_cast<uint32_t*>(&b1_v1)};

                mma_m16n8k16_bf16(c1, a_frag, b_frag1);
            }


            __syncthreads();
            smem_buf = next_smem_buf;
        }

        int r_lo = lane_id / 4;
        int r_hi = r_lo + 8;
        int c_col0 = 2 * (lane_id % 4);
        int c_col1 = c_col0 + 1;

        int warp_n = n_base + warp_id * 16;
        int out_c0 = warp_n + c_col0;
        int out_c1 = warp_n + c_col1;
        int out_c2 = warp_n + 8 + c_col0;
        int out_c3 = warp_n + 8 + c_col1;

        const float scale_factor = 0.001f;

        if (split_k_slices == 1) {
            if (r_lo < M && out_c0 < N) C_accum[r_lo * N + out_c0] = c0[0] * scale_factor;
            if (r_lo < M && out_c1 < N) C_accum[r_lo * N + out_c1] = c0[1] * scale_factor;
            if (r_hi < M && out_c0 < N) C_accum[r_hi * N + out_c0] = c0[2] * scale_factor;
            if (r_hi < M && out_c1 < N) C_accum[r_hi * N + out_c1] = c0[3] * scale_factor;

            if (r_lo < M && out_c2 < N) C_accum[r_lo * N + out_c2] = c1[0] * scale_factor;
            if (r_lo < M && out_c3 < N) C_accum[r_lo * N + out_c3] = c1[1] * scale_factor;
            if (r_hi < M && out_c2 < N) C_accum[r_hi * N + out_c2] = c1[2] * scale_factor;
            if (r_hi < M && out_c3 < N) C_accum[r_hi * N + out_c3] = c1[3] * scale_factor;
        } else {
            if (r_lo < M && out_c0 < N) atomicAdd(&C_accum[r_lo * N + out_c0], c0[0] * scale_factor);
            if (r_lo < M && out_c1 < N) atomicAdd(&C_accum[r_lo * N + out_c1], c0[1] * scale_factor);
            if (r_hi < M && out_c0 < N) atomicAdd(&C_accum[r_hi * N + out_c0], c0[2] * scale_factor);
            if (r_hi < M && out_c1 < N) atomicAdd(&C_accum[r_hi * N + out_c1], c0[3] * scale_factor);

            if (r_lo < M && out_c2 < N) atomicAdd(&C_accum[r_lo * N + out_c2], c1[0] * scale_factor);
            if (r_lo < M && out_c3 < N) atomicAdd(&C_accum[r_lo * N + out_c3], c1[1] * scale_factor);
            if (r_hi < M && out_c2 < N) atomicAdd(&C_accum[r_hi * N + out_c2], c1[2] * scale_factor);
            if (r_hi < M && out_c3 < N) atomicAdd(&C_accum[r_hi * N + out_c3], c1[3] * scale_factor);
        }
    }
}

void benchmark_shape(int M, int K, int N, const char* name, int split_k) {
    size_t a_bytes = M * K * sizeof(__nv_bfloat16);
    size_t w_bytes = (K / 8) * N * sizeof(uint32_t);
    size_t c_bytes = M * N * sizeof(float);

    int num_buffers = (120 * 1024 * 1024) / w_bytes + 2;
    if (num_buffers < 4) num_buffers = 4;

    uint4** d_W_pool = (uint4**)malloc(num_buffers * sizeof(uint4*));
    for (int b = 0; b < num_buffers; ++b) {
        CHECK_CUDA(cudaMalloc(&d_W_pool[b], w_bytes));
        CHECK_CUDA(cudaMemset(d_W_pool[b], 0x5A, w_bytes));
    }
    __nv_bfloat16 *d_A;
    float *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_C, c_bytes));
    CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));

    int n_tiles = (N + 127) / 128;
    int total_work = n_tiles * split_k;
    dim3 grid(total_work > 384 ? 384 : total_work);
    dim3 block(256);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < 10; ++i) {
        w4a16_gemm_128tile_kernel<<<grid, block>>>(d_A, d_W_pool[0], d_C, M, K, N, split_k);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    int iters = 60;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        if (split_k > 1) cudaMemsetAsync(d_C, 0, c_bytes);
        w4a16_gemm_128tile_kernel<<<grid, block>>>(d_A, d_W_pool[i % num_buffers], d_C, M, K, N, split_k);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iters;
    double dram_bw = (w_bytes) / (avg_ms * 1e-3) / 1e9;

    printf("  %s [M=%d, K=%d, N=%d] SplitK=%d, Grid=%d:\n", name, M, K, N, split_k, grid.x);
    printf("    -> Latency: %6.3f ms (%5.1f us) | Cold DRAM BW: %6.2f GB/s (%4.1f%% of 256 GB/s)\n",
           avg_ms, avg_ms * 1000.0f, dram_bw, (dram_bw / 256.0) * 100.0);

    for (int b = 0; b < num_buffers; ++b) CHECK_CUDA(cudaFree(d_W_pool[b]));
    free(d_W_pool);
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
}

int main() {
    printf("====================================================================\n");
    printf("UPGRADED 128-COLUMN TILE W4A16 GEMM BENCHMARK (sm_89 AD106 B=16)\n");
    printf("====================================================================\n");

    benchmark_shape(16, 4096, 24576, "Gate+Up MLP", 1);
    benchmark_shape(16, 4096, 24576, "Gate+Up MLP", 2);
    benchmark_shape(16, 12288, 4096, "Down MLP", 1);
    benchmark_shape(16, 12288, 4096, "Down MLP", 2);
    benchmark_shape(16, 12288, 4096, "Down MLP", 4);
    benchmark_shape(16, 4096, 12288, "Fused QKV", 1);
    benchmark_shape(16, 4096, 12288, "Fused QKV", 2);
    benchmark_shape(16, 4096, 4096, "Output Proj", 1);
    benchmark_shape(16, 4096, 4096, "Output Proj", 2);
    benchmark_shape(16, 4096, 4096, "Output Proj", 4);

    return 0;
}
