#!/usr/bin/env python3
"""
Downloads ONLY the 15 real MTP tensors (464 MB) directly from HuggingFace
using HTTP Range requests. Zero need to download 18 GB of unneeded safetensors shards!
"""

import os
import sys
import json
import struct
import time
import urllib.request
import numpy as np

HF_REPO = "Qwen/Qwen3.5-9B"
OUTPUT_NPZ = "data/mtp_raw_bf16.npz"

SHARDS = [
    "model.safetensors-00002-of-00004.safetensors",
    "model.safetensors-00003-of-00004.safetensors",
    "model.safetensors-00004-of-00004.safetensors"
]

def fetch_range(url, start_byte, end_byte, max_retries=5):
    headers = {
        "Range": f"bytes={start_byte}-{end_byte}",
        "User-Agent": "Mozilla/5.0"
    }
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(1.5 * (attempt + 1))

def download_mtp_weights():
    os.makedirs("data", exist_ok=True)
    print("=" * 80)
    print("DOWNLOADING REAL QWEN 3.5 9B MTP WEIGHTS VIA HTTP RANGE REQUESTS")
    print(f"HuggingFace Repository: {HF_REPO}")
    print(f"Target Output: {OUTPUT_NPZ}")
    print("=" * 80)

    tensors_to_download = {}

    for shard in SHARDS:
        url = f"https://huggingface.co/{HF_REPO}/resolve/main/{shard}"
        print(f"\n[Scanning Header] {shard}...")
        
        # Read 8 bytes header length
        hdr_len_bytes = fetch_range(url, 0, 7)
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        
        # Read JSON header
        hdr_json_bytes = fetch_range(url, 8, 7 + hdr_len)
        hdr = json.loads(hdr_json_bytes.decode("utf-8"))
        
        data_base_offset = 8 + hdr_len

        for name, meta in hdr.items():
            if "mtp" in name.lower():
                offsets = meta["data_offsets"]
                shape = meta["shape"]
                dtype = meta["dtype"]
                byte_start = data_base_offset + offsets[0]
                byte_end = data_base_offset + offsets[1] - 1
                size_bytes = offsets[1] - offsets[0]
                
                tensors_to_download[name] = {
                    "url": url,
                    "shard": shard,
                    "shape": shape,
                    "dtype": dtype,
                    "byte_start": byte_start,
                    "byte_end": byte_end,
                    "size_bytes": size_bytes
                }
                print(f"  Found: {name} (shape {shape}, {size_bytes / (1024*1024):.2f} MB)")

    total_mb = sum(t["size_bytes"] for t in tensors_to_download.values()) / (1024 * 1024)
    print(f"\nTotal MTP payload to download: {total_mb:.2f} MB across {len(tensors_to_download)} tensors.")

    t0 = time.time()
    tensors_dict = {}

    for idx, (name, meta) in enumerate(tensors_to_download.items(), 1):
        sz_mb = meta["size_bytes"] / (1024 * 1024)
        print(f"[{idx:02d}/{len(tensors_to_download):02d}] Fetching {name} ({sz_mb:.2f} MB)...", end="", flush=True)
        t_start = time.time()
        raw_bytes = fetch_range(meta["url"], meta["byte_start"], meta["byte_end"])
        elapsed = time.time() - t_start
        mb_s = sz_mb / elapsed if elapsed > 0 else 0.0

        # Parse into numpy array
        if meta["dtype"] == "BF16":
            arr_u16 = np.frombuffer(raw_bytes, dtype=np.uint16)
            arr = arr_u16.reshape(meta["shape"])
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(meta["shape"])
        else:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)

        tensors_dict[name] = arr
        print(f" Done in {elapsed:.2f}s ({mb_s:.1f} MB/s).")

    print(f"\nSaving {len(tensors_dict)} tensors to {OUTPUT_NPZ}...")
    np.savez_compressed(OUTPUT_NPZ, **tensors_dict)
    npz_mb = os.path.getsize(OUTPUT_NPZ) / (1024 * 1024)
    print(f"SUCCESS! Saved {OUTPUT_NPZ} ({npz_mb:.2f} MB) in {time.time() - t0:.2f}s total.")

if __name__ == "__main__":
    download_mtp_weights()
