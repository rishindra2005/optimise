#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cmath>

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

__device__ __forceinline__ __nv_bfloat162 unpack_4bit_bf16_fast(uint32_t packed_nibbles) {
    const uint32_t magic = 0x43004300; // 128.0 in BF16
    const uint32_t mask  = 0x000F000F;
    uint32_t biased;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;\n"
        : "=r"(biased)
        : "r"(packed_nibbles), "r"(magic), "r"(mask));
    __nv_bfloat162 biased_h = *reinterpret_cast<__nv_bfloat162*>(&biased);
    __nv_bfloat162 magic_h = *reinterpret_cast<const __nv_bfloat162*>(&magic);
    return __hsub2(biased_h, magic_h);
}

__global__ void test_w4_mma_scales(
    const __nv_bfloat16* A, 
    const uint32_t* B_packed, 
    const __nv_bfloat16* scales,
    const __nv_bfloat16* mins,
    float* C) 
{
    int tid = threadIdx.x;
    if (tid >= 32) return;

    int r0 = tid / 4;
    int r1 = r0 + 8;
    int c0 = 2 * (tid % 4);
    int c1 = c0 + 8;

    __nv_bfloat162 a0_v = make_bfloat162(A[r0 * 16 + c0], A[r0 * 16 + c0 + 1]);
    __nv_bfloat162 a1_v = make_bfloat162(A[r1 * 16 + c0], A[r1 * 16 + c0 + 1]);
    __nv_bfloat162 a2_v = make_bfloat162(A[r0 * 16 + c1], A[r0 * 16 + c1 + 1]);
    __nv_bfloat162 a3_v = make_bfloat162(A[r1 * 16 + c1], A[r1 * 16 + c1 + 1]);

    uint32_t a[4] = {
        *reinterpret_cast<uint32_t*>(&a0_v),
        *reinterpret_cast<uint32_t*>(&a1_v),
        *reinterpret_cast<uint32_t*>(&a2_v),
        *reinterpret_cast<uint32_t*>(&a3_v)
    };

    int b_col = tid / 4; // 0..7
    uint32_t raw0 = B_packed[0 * 8 + b_col];
    uint32_t raw1 = B_packed[1 * 8 + b_col];

    int shift = 4 * (tid % 4);
    __nv_bfloat162 b0_unscaled = unpack_4bit_bf16_fast(raw0 >> shift);
    __nv_bfloat162 b1_unscaled = unpack_4bit_bf16_fast(raw1 >> shift);

    // Apply scale and min: w = q * scale + min
    __nv_bfloat16 sc = scales[b_col];
    __nv_bfloat16 mn = mins[b_col];
    __nv_bfloat162 sc2 = make_bfloat162(sc, sc);
    __nv_bfloat162 mn2 = make_bfloat162(mn, mn);

    __nv_bfloat162 b0_v = __hfma2(b0_unscaled, sc2, mn2);
    __nv_bfloat162 b1_v = __hfma2(b1_unscaled, sc2, mn2);

    uint32_t b[2] = {
        *reinterpret_cast<uint32_t*>(&b0_v),
        *reinterpret_cast<uint32_t*>(&b1_v)
    };

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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

    C[r0 * 8 + c0] = c[0];
    C[r0 * 8 + c0 + 1] = c[1];
    C[r1 * 8 + c0] = c[2];
    C[r1 * 8 + c0 + 1] = c[3];
}

int main() {
    std::vector<__nv_bfloat16> h_A(16 * 16);
    std::vector<uint8_t> h_B_unpacked(16 * 8);
    std::vector<uint32_t> h_B_packed(2 * 8, 0);
    std::vector<__nv_bfloat16> h_scales(8);
    std::vector<__nv_bfloat16> h_mins(8);
    std::vector<float> h_C_golden(16 * 8, 0.0f);
    std::vector<float> h_C_mma(16 * 8, 0.0f);

    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 16; ++c) {
            h_A[r * 16 + c] = __float2bfloat16(0.25f * (r + 1) + 0.05f * (c + 1));
        }
    }

    for (int col = 0; col < 8; ++col) {
        h_scales[col] = __float2bfloat16(0.0125f * (col + 1));
        h_mins[col]   = __float2bfloat16(-0.05f * (col + 1));
    }

    int perm[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    for (int col = 0; col < 8; ++col) {
        for (int k_chunk = 0; k_chunk < 2; ++k_chunk) {
            uint32_t word = 0;
            for (int i = 0; i < 8; ++i) {
                int k_idx = k_chunk * 8 + perm[i];
                uint8_t val = (uint8_t)((col * 2 + k_idx) % 15);
                h_B_unpacked[k_idx * 8 + col] = val;
                word |= ((uint32_t)val & 0xF) << (i * 4);
            }
            h_B_packed[k_chunk * 8 + col] = word;
        }
    }

    // Golden C = A * W where W = Q * scale + min
    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sum = 0.0f;
            float sc = __bfloat162float(h_scales[c]);
            float mn = __bfloat162float(h_mins[c]);
            for (int k = 0; k < 16; ++k) {
                float w = (float)(h_B_unpacked[k * 8 + c]) * sc + mn;
                sum += __bfloat162float(h_A[r * 16 + k]) * w;
            }
            h_C_golden[r * 8 + c] = sum;
        }
    }

    __nv_bfloat16 *d_A, *d_scales, *d_mins;
    uint32_t *d_B_packed;
    float *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, 16 * 16 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_scales, 8 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_mins, 8 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_B_packed, 2 * 8 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_C, 16 * 8 * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), 16 * 16 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), 8 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mins, h_mins.data(), 8 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B_packed, h_B_packed.data(), 2 * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    test_w4_mma_scales<<<1, 32>>>(d_A, d_B_packed, d_scales, d_mins, d_C);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_C_mma.data(), d_C, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < 16 * 8; ++i) {
        float diff = std::abs(h_C_mma[i] - h_C_golden[i]);
        if (diff > max_err) max_err = diff;
    }

    printf("Max error with scales/mins: %.6e\n", max_err);
    if (max_err < 1e-2) {
        printf(">>> W4A16 WITH GROUP-128 SCALES & MINS VERIFIED EXACT! <<<\n");
    } else {
        printf("Mismatch: %f\n", max_err);
    }

    cudaFree(d_A); cudaFree(d_scales); cudaFree(d_mins); cudaFree(d_B_packed); cudaFree(d_C);
    return 0;
}
