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

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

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

__global__ void __launch_bounds__(256, 2) w4a16_lm_head_async_kernel(
    const __nv_bfloat16* __restrict__ A,          // [M=16, K=4096]
    const uint4* __restrict__ W_q4,               // [K/64, N/128, 256] packed weights
    float* __restrict__ d_block_candidates_val,
    int32_t* __restrict__ d_block_candidates_id,
    int M, int K, int N) 
{
    int tid = threadIdx.x; // 0..255
    int warp_id = tid / 32; // 0..7
    int lane_id = tid % 32; // 0..31

    int n_tiles = (N + 127) / 128; // 1940
    int total_blocks = gridDim.x;

    __shared__ __align__(128) __nv_bfloat16 sA[2][16][64];
    __shared__ __align__(128) uint4 sW[2][256];
    __shared__ float s_warp_max[16][8];
    __shared__ int32_t s_warp_id[16][8];

    int a_load_row = tid / 8;
    int a_load_col = (tid % 8) * 8;
    uint32_t shift = 4 * (lane_id % 4);

    for (int tile_n = blockIdx.x; tile_n < n_tiles; tile_n += total_blocks) {
        int n_base = tile_n * 128;
        int w_tile_stride = n_tiles * 256;

        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        int smem_buf = 0;

        // Issue initial async copy for K=0
        if (tid < 128 && a_load_row < M && a_load_col < K) {
            cp_async16(&sA[0][a_load_row][a_load_col], &A[a_load_row * K + a_load_col]);
        }
        const uint4* w_src = &W_q4[0 * w_tile_stride + tile_n * 256 + tid];
        cp_async16(&sW[0][tid], w_src);
        cp_async_commit();
        cp_async_wait();
        __syncthreads();

        for (int k_idx = 0; k_idx < K; k_idx += 64) {
            int next_k = k_idx + 64;
            int next_smem_buf = 1 - smem_buf;

            // Issue next async copy
            if (next_k < K) {
                if (tid < 128 && a_load_row < M && (next_k + a_load_col) < K) {
                    cp_async16(&sA[next_smem_buf][a_load_row][a_load_col], &A[a_load_row * K + (next_k + a_load_col)]);
                }
                const uint4* next_w_src = &W_q4[(next_k / 64) * w_tile_stride + tile_n * 256 + tid];
                cp_async16(&sW[next_smem_buf][tid], next_w_src);
                cp_async_commit();
            }

            // Unroll 4 sub-steps of K=16
            #pragma unroll
            for (int sub_k = 0; sub_k < 64; sub_k += 16) {
                int k_sub_idx = sub_k / 16;

                int a_r0 = lane_id / 4;
                int a_r1 = a_r0 + 8;
                int a_c0 = sub_k + 2 * (lane_id % 4);
                int a_c1 = a_c0 + 8;

                __nv_bfloat162 a0_v = make_bfloat162(sA[smem_buf][a_r0][a_c0], sA[smem_buf][a_r0][a_c0 + 1]);
                __nv_bfloat162 a1_v = make_bfloat162(sA[smem_buf][a_r1][a_c0], sA[smem_buf][a_r1][a_c0 + 1]);
                __nv_bfloat162 a2_v = make_bfloat162(sA[smem_buf][a_r0][a_c1], sA[smem_buf][a_r0][a_c1 + 1]);
                __nv_bfloat162 a3_v = make_bfloat162(sA[smem_buf][a_r1][a_c1], sA[smem_buf][a_r1][a_c1 + 1]);

                uint32_t a_frag[4] = {
                    *reinterpret_cast<uint32_t*>(&a0_v),
                    *reinterpret_cast<uint32_t*>(&a1_v),
                    *reinterpret_cast<uint32_t*>(&a2_v),
                    *reinterpret_cast<uint32_t*>(&a3_v)
                };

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

            if (next_k < K) {
                cp_async_wait();
            }
            __syncthreads();
            smem_buf = next_smem_buf;
        }

        // Epilogue
        int r_lo = lane_id / 4;
        int r_hi = r_lo + 8;
        int c_col0 = 2 * (lane_id % 4);
        int c_col1 = c_col0 + 1;

        int warp_col_base = n_base + warp_id * 16;
        int id0 = warp_col_base + c_col0;
        int id1 = warp_col_base + c_col1;
        int id2 = warp_col_base + 8 + c_col0;
        int id3 = warp_col_base + 8 + c_col1;

        float max_val_lo = c0[0]; int32_t max_id_lo = id0;
        if (id1 < N && c0[1] > max_val_lo) { max_val_lo = c0[1]; max_id_lo = id1; }
        if (id2 < N && c1[0] > max_val_lo) { max_val_lo = c1[0]; max_id_lo = id2; }
        if (id3 < N && c1[1] > max_val_lo) { max_val_lo = c1[1]; max_id_lo = id3; }

        float max_val_hi = c0[2]; int32_t max_id_hi = id0;
        if (id1 < N && c0[3] > max_val_hi) { max_val_hi = c0[3]; max_id_hi = id1; }
        if (id2 < N && c1[2] > max_val_hi) { max_val_hi = c1[2]; max_id_hi = id2; }
        if (id3 < N && c1[3] > max_val_hi) { max_val_hi = c1[3]; max_id_hi = id3; }

        #pragma unroll
        for (int delta : {1, 2}) {
            float other_v_lo = __shfl_xor_sync(0xFFFFFFFF, max_val_lo, delta);
            int32_t other_id_lo  = __shfl_xor_sync(0xFFFFFFFF, max_id_lo, delta);
            if (other_v_lo > max_val_lo) { max_val_lo = other_v_lo; max_id_lo = other_id_lo; }

            float other_v_hi = __shfl_xor_sync(0xFFFFFFFF, max_val_hi, delta);
            int32_t other_id_hi  = __shfl_xor_sync(0xFFFFFFFF, max_id_hi, delta);
            if (other_v_hi > max_val_hi) { max_val_hi = other_v_hi; max_id_hi = other_id_hi; }
        }

        if ((lane_id % 4) == 0) {
            s_warp_max[r_lo][warp_id] = max_val_lo;
            s_warp_id[r_lo][warp_id]  = max_id_lo;

            s_warp_max[r_hi][warp_id] = max_val_hi;
            s_warp_id[r_hi][warp_id]  = max_id_hi;
        }
        __syncthreads();

        if (tid < 16) {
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

            d_block_candidates_val[r * n_tiles + tile_n] = block_max_v;
            d_block_candidates_id[r * n_tiles + tile_n]  = block_max_id;
        }
    }
}

int main() {
    int M = 16, K = 4096, N = 248320;
    int n_tiles = (N + 127) / 128; // 1940
    size_t a_bytes = M * K * sizeof(__nv_bfloat16);
    size_t w_bytes = (size_t)(K / 8) * N * sizeof(uint32_t); // 508.56 MB
    size_t cand_v_bytes = (size_t)M * n_tiles * sizeof(float);
    size_t cand_i_bytes = (size_t)M * n_tiles * sizeof(int32_t);

    __nv_bfloat16 *d_A;
    uint4 *d_W;
    float *d_cand_v;
    int32_t *d_cand_i;

    CHECK_CUDA(cudaMalloc(&d_A, a_bytes));
    CHECK_CUDA(cudaMalloc(&d_W, w_bytes));
    CHECK_CUDA(cudaMalloc(&d_cand_v, cand_v_bytes));
    CHECK_CUDA(cudaMalloc(&d_cand_i, cand_i_bytes));

    CHECK_CUDA(cudaMemset(d_A, 0x3F, a_bytes));
    CHECK_CUDA(cudaMemset(d_W, 0x5A, w_bytes));

    dim3 block(256);
    int iters = 40;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (int g : {144, 216, 288, 384, 1940}) {
        dim3 grid(g);
        // Warmup
        w4a16_lm_head_async_kernel<<<grid, block>>>(d_A, d_W, d_cand_v, d_cand_i, M, K, N);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            w4a16_lm_head_async_kernel<<<grid, block>>>(d_A, d_W, d_cand_v, d_cand_i, M, K, N);
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        float avg_ms = ms / iters;
        double bw = (w_bytes) / (avg_ms * 1e-3) / 1e9;
        printf("Async CP Grid=%4d: Latency=%.3f ms (%.1f us) | DRAM BW=%.2f GB/s (%.1f%% of 256 GB/s)\n",
               g, avg_ms, avg_ms * 1000.0, bw, (bw / 256.0) * 100.0);
    }

    return 0;
}
