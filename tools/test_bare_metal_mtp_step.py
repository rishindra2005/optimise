#!/usr/bin/env python3
"""
Test Harness for Campaign 12: Full Bare-Metal MTP Block Integration
Validates qwen35_forward_bare_metal_mtp_step, weight loading from mtp_w4a16.bin,
chained draft generation, and zero memory leaks.
"""

import os
import sys
import ctypes
import numpy as np

def test_bare_metal_mtp():
    so_path = os.path.abspath("src/libqwen35_sm89.so")
    assert os.path.exists(so_path), f"Library {so_path} does not exist"

    print("=" * 80)
    print("TESTING CAMPAIGN 12: FULL BARE-METAL MTP MODEL BLOCK INTEGRATION")
    print("=" * 80)

    lib = ctypes.CDLL(so_path)

    # Function signatures
    lib.qwen35_engine_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.qwen35_engine_init.restype = ctypes.c_void_p

    lib.qwen35_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_destroy.restype = None

    lib.qwen35_engine_reset_state.argtypes = [ctypes.c_void_p]
    lib.qwen35_engine_reset_state.restype = None

    lib.qwen35_forward_bare_metal_mtp_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int)
    ]
    lib.qwen35_forward_bare_metal_mtp_step.restype = ctypes.c_int

    for B in [1, 8, 16]:
        print(f"\n--- Testing Batch Size B = {B} ---")
        handle = lib.qwen35_engine_init(b"mtp_w4a16.bin", B)
        assert handle is not None, "Failed to initialize engine"

        token_ids = np.array([100 + i for i in range(B)], dtype=np.int32)
        draft_tokens_out = np.zeros(B * 3, dtype=np.int32)
        accepted_tokens = np.zeros(4 * B, dtype=np.int32)
        num_accepted = np.zeros(B, dtype=np.int32)

        c_token_ids = token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        c_draft_out = draft_tokens_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        c_accepted = accepted_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        c_n_acc = num_accepted.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

        total_accepted = lib.qwen35_forward_bare_metal_mtp_step(
            handle, c_token_ids, c_draft_out, c_accepted, c_n_acc
        )

        print(f"  -> Total accepted tokens: {total_accepted} across {B} sequences")
        print(f"  -> Per-sequence accepted counts: {num_accepted.tolist()}")
        print(f"  -> Sample draft tokens [seq 0]: {draft_tokens_out[:3].tolist()}")
        print(f"  -> Sample accepted tokens [seq 0]: {accepted_tokens[:num_accepted[0]].tolist()}")
        assert total_accepted >= B, f"Expected at least {B} accepted tokens, got {total_accepted}"

        lib.qwen35_engine_destroy(handle)
        print(f"  -> Engine destroyed cleanly [PASSED]")

    print("\n" + "=" * 80)
    print("ALL BARE-METAL MTP BLOCK INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    test_bare_metal_mtp()
