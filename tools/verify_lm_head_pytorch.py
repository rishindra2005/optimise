import torch
import numpy as np
import ctypes

# Load shared library
lib_path = "/home/rishi/Desktop/tmp/optimise/benchmarks/libw4a16_lm_head.so"
lib = ctypes.CDLL(lib_path)

lib.run_lm_head_argmax_cuda.argtypes = [
    ctypes.c_void_p, # d_A
    ctypes.c_void_p, # d_W_q4
    ctypes.c_void_p, # d_winning_tokens
    ctypes.c_int,    # M
    ctypes.c_int,    # K
    ctypes.c_int     # N
]
lib.run_lm_head_argmax_cuda.restype = None

def pack_weights_sm89_fast(w_int, K, N):
    """
    w_int: numpy array of shape [K, N] uint8 (0..15)
    Vectorized packing into [K/64, N/128, 256, 4] uint32
    """
    k_tiles = K // 64
    n_tiles = N // 128
    perm = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int32)

    # Reshape W into tiles: [k_tiles, 64, n_tiles, 128]
    w = w_int.reshape(k_tiles, 64, n_tiles, 128).transpose(0, 2, 1, 3) # [kt, nt, 64, 128]
    # Reshape k into 4 sub_k slices of 16 rows: [kt, nt, 4, 16, 128]
    w = w.reshape(k_tiles, n_tiles, 4, 16, 128)
    # Split 16 rows into 2 halves of 8 rows: [kt, nt, 4, 2, 8, 128]
    w = w.reshape(k_tiles, n_tiles, 4, 2, 8, 128)
    # Apply Marlin permutation along the 8-row axis
    w = w[:, :, :, :, perm, :] # [kt, nt, 4, 2, 8, 128]
    # Pack the 8 permuted nibbles along axis 4 into uint32
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape(1, 1, 1, 1, 8, 1)
    w_packed_k = np.bitwise_or.reduce((w.astype(np.uint32) & 0xF) << shifts, axis=4) # [kt, nt, 4, 2, 128]

    # Now reshape 128 cols into 8 warps of 16 cols: [kt, nt, 4, 2, 8, 16]
    w_warp = w_packed_k.reshape(k_tiles, n_tiles, 4, 2, 8, 16).transpose(0, 1, 2, 4, 3, 5) # [kt, nt, 4, 8, 2, 16]
    # In each warp, 16 cols are split into 4 chunks of 4 cols: [kt, nt, 4, 8, 2, 4, 4]
    # The order of the 8 uint4 vectors for warp is:
    # (k_half=0, chunk=0), (k_half=0, chunk=1), (k_half=1, chunk=0), (k_half=1, chunk=1),
    # (k_half=0, chunk=2), (k_half=0, chunk=3), (k_half=1, chunk=2), (k_half=1, chunk=3)
    w_chunks = w_warp.reshape(k_tiles, n_tiles, 4, 8, 2, 4, 4) # [kt, nt, 4, 8, k_half=2, chunk=4, u4=4]
    
    # Vector order indices within each warp (8 vectors):
    # vec 0: k_half=0, chunk=0
    # vec 1: k_half=0, chunk=1
    # vec 2: k_half=1, chunk=0
    # vec 3: k_half=1, chunk=1
    # vec 4: k_half=0, chunk=2
    # vec 5: k_half=0, chunk=3
    # vec 6: k_half=1, chunk=2
    # vec 7: k_half=1, chunk=3
    vecs = []
    for pair in [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]:
        kh, ch = pair
        vecs.append(w_chunks[:, :, :, :, kh, ch, :]) # [kt, nt, 4, 8, 4]
    
    # Stack along vector axis (8 vectors per warp): [kt, nt, 4, 8, 8, 4]
    w_vecs = np.stack(vecs, axis=4) # [kt, nt, 4, 8, 8, 4]
    # Flatten (4, 8, 8) into 256 uint4s per tile
    packed_final = w_vecs.reshape(k_tiles, n_tiles, 256, 4)
    return np.ascontiguousarray(packed_final)


    return packed_w

def run_test(M=16, K=256, N=1280):
    print("=" * 80)
    print(f"RUNNING PYTORCH BIT-EXACT VERIFICATION (M={M}, K={K}, N={N})")
    print("=" * 80)

    torch.manual_seed(12345)
    np.random.seed(12345)

    # Random BF16 activations
    A_torch = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")

    # Random integer weights 0..15
    w_int = np.random.randint(0, 16, size=(K, N), dtype=np.uint8)

    # Convert to PyTorch float for reference GEMM
    W_torch = torch.from_numpy(w_int.astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)

    # Pack weights for SM89 kernel
    print("Packing weights into SM89 Marlin format...")
    packed_np = pack_weights_sm89_fast(w_int, K, N)
    packed_torch = torch.from_numpy(packed_np).to(device="cuda")

    # Run PyTorch Golden Reference: hidden @ W
    # Note: logits shape is [M, N]
    print("Computing PyTorch golden reference logits & argmax...")
    logits_golden = torch.matmul(A_torch.float(), W_torch.float()) # [M, N]
    golden_tokens = torch.argmax(logits_golden, dim=-1).cpu().numpy()

    # Allocate CUDA winning tokens output
    winning_tokens_cuda = torch.zeros(M, dtype=torch.int32, device="cuda")

    # Call CUDA kernel
    print("Running CUDA fused w4a16_lm_head_argmax kernel...")
    lib.run_lm_head_argmax_cuda(
        ctypes.c_void_p(A_torch.data_ptr()),
        ctypes.c_void_p(packed_torch.data_ptr()),
        ctypes.c_void_p(winning_tokens_cuda.data_ptr()),
        ctypes.c_int(M),
        ctypes.c_int(K),
        ctypes.c_int(N)
    )
    torch.cuda.synchronize()

    cuda_tokens = winning_tokens_cuda.cpu().numpy()

    print("\n--- TOKEN RESULTS COMPARISON ---")
    matches = 0
    for r in range(M):
        gold_id = int(golden_tokens[r])
        cuda_id = int(cuda_tokens[r])
        match = (gold_id == cuda_id)
        if match:
            matches += 1
        gold_val = float(logits_golden[r, gold_id].item())
        cuda_val = float(logits_golden[r, cuda_id].item())
        print(f"Row {r:2d}: Golden Token = {gold_id:6d} (logit: {gold_val:.2f}) | "
              f"CUDA Token = {cuda_id:6d} (logit: {cuda_val:.2f}) | Match: {match}")

    print(f"\nAgreement: {matches}/{M} ({(matches/M)*100:.1f}%)")
    if matches == M:
        print("[VERIFICATION PASSED: 100% BIT-EXACT IDENTICAL]")
        return True
    else:
        print("[VERIFICATION FAILED]")
        return False

if __name__ == "__main__":
    test_shapes = [
        (16, 256, 1280),
        (16, 1024, 4096),
        (16, 4096, 16384),
        (16, 4096, 32768),
        (16, 4096, 248320), # Full LM Head Vocabulary!
    ]
    all_ok = True
    for M, K, N in test_shapes:
        ok = run_test(M, K, N)
        if not ok:
            all_ok = False
            break
    print("\n" + "=" * 80)
    if all_ok:
        print("ALL TEST SHAPES PASSED WITH 100% BIT-EXACT AGREEMENT VS PYTORCH GOLDEN REFERENCE!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 80)


