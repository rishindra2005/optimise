import os
import sys
import time
import json
import subprocess
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

SERVER_BIN = "/home/rishi/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.56.0/llama-server"
LIB_PATH = "/home/rishi/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.56.0:/home/rishi/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1"
MODEL_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
PORT = 8097
HOST = "127.0.0.1"

# Theoretical hardware specifications
THEORETICAL_GPU_BW_GBS = 256.0   # RTX 4070 Laptop GDDR6 (128-bit @ 16 Gbps)
THEORETICAL_PEAK_FP16_TFLOPS = 120.0 # Dense FP16 Tensor Cores
MODEL_PARAMS = 9.0e9             # 9.0 Billion parameters
MODEL_WEIGHT_SIZE_GB = 5.24      # In-memory weight size (Q4_K_M)
TOTAL_VRAM_MIB = 8188            # Total GPU capacity

def get_vram_usage():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return 0

def wait_for_server(timeout=35):
    start = time.time()
    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(f"http://{HOST}:{PORT}/health")
            with urllib.request.urlopen(req, timeout=1) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False

def query_slot(prompt, n_predict=35):
    payload = {
        "prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "n_predict": n_predict,
        "temperature": 0.7,
        "stream": False
    }
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        t1 = time.time()
        
        timings = res.get("timings", {})
        t_prompt_ms = timings.get("prompt_ms", 0.0)
        t_predicted_ms = timings.get("predicted_ms", 0.0)
        tokens_evaluated = res.get("tokens_evaluated", len(prompt.split()))
        tokens_predicted = res.get("tokens_predicted", n_predict)
        
        tps = tokens_predicted / (t_predicted_ms / 1000.0) if t_predicted_ms > 0 else (tokens_predicted / max(0.01, t1 - t0))
        prefill_tps = tokens_evaluated / (t_prompt_ms / 1000.0) if t_prompt_ms > 0 else 0.0
        
        return {
            "success": True,
            "tokens_evaluated": tokens_evaluated,
            "tokens_predicted": tokens_predicted,
            "ttft_ms": t_prompt_ms,
            "prefill_tps": prefill_tps,
            "decode_tps": tps,
            "wall_time": t1 - t0
        }
    except urllib.error.HTTPError as e:
        return {
            "success": False,
            "error": f"HTTP {e.code}: {e.reason}",
            "tokens_evaluated": 0,
            "tokens_predicted": 0,
            "ttft_ms": 0,
            "prefill_tps": 0,
            "decode_tps": 0,
            "wall_time": 0
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "tokens_evaluated": 0,
            "tokens_predicted": 0,
            "ttft_ms": 0,
            "prefill_tps": 0,
            "decode_tps": 0,
            "wall_time": 0
        }

def build_prompt(target_tokens):
    block = "Modern high performance computing architectures rely heavily on memory hierarchy design, including multi-level cache subsystems, unified memory architectures, high bandwidth memory interfaces, and vector processing units. "
    reps = max(1, target_tokens // 25)
    return "Summarize this technical analysis:\n" + (block * reps)

def run_server(parallel, ctx_size):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = LIB_PATH
    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "-ngl", "999",       # 0 CPU offload -> 100% on GPU
        "--parallel", str(parallel),
        "--ctx-size", str(ctx_size),
        "--batch-size", "2048",
        "--ubatch-size", "512",
        "--flash-attn", "on",
        "--port", str(PORT),
        "--host", HOST,
        "--threads", "12"
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if not wait_for_server(35):
        proc.kill()
        raise RuntimeError(f"Server failed to start for parallel={parallel}, ctx={ctx_size}")
    return proc

def main():
    print("=" * 80)
    print("COMPREHENSIVE 3D GPU BOTTLENECK EXPERIMENT ON QWEN 3.5 9B (0 CPU OFFLOAD)")
    print(f"Device: NVIDIA GeForce RTX 4070 Laptop GPU (8GB GDDR6, 256 GB/s, 120 TFLOPS)")
    print("=" * 80)

    # Parametric sweep design:
    # Batch sizes with custom server context budgets to maximize per-slot capacity
    test_configs = [
        {"batch": 1, "ctx_size": 4096, "prompts": [64, 256, 512, 1024, 2048]},
        {"batch": 2, "ctx_size": 8192, "prompts": [64, 256, 512, 1024, 2048]},
        {"batch": 4, "ctx_size": 8192, "prompts": [64, 256, 512, 1024]},
        {"batch": 8, "ctx_size": 16384, "prompts": [64, 256, 512, 1024]},
        {"batch": 12, "ctx_size": 16384, "prompts": [64, 256, 512]},
        {"batch": 16, "ctx_size": 16384, "prompts": [64, 256, 512]},
    ]
    
    results = []

    print("\n--- PHASE 1: 3D PARAMETRIC GRID SWEEP (Batch x Context x Metrics) ---")
    
    for cfg in test_configs:
        b = cfg["batch"]
        ctx = cfg["ctx_size"]
        prompts = cfg["prompts"]
        
        print(f"\n[Config] Launching Batch={b} | Total Context={ctx} | Slot Context={ctx//b} tokens...")
        proc = None
        try:
            proc = run_server(parallel=b, ctx_size=ctx)
            time.sleep(1.5)
            vram_start = get_vram_usage()
            print(f"  -> Server loaded! Active VRAM: {vram_start} MiB / {TOTAL_VRAM_MIB} MiB ({vram_start/TOTAL_VRAM_MIB*100:.1f}%)")
            
            for plen in prompts:
                prompt_text = build_prompt(plen)
                
                t_start = time.time()
                if b == 1:
                    slot_res = [query_slot(prompt_text, n_predict=35)]
                else:
                    with ThreadPoolExecutor(max_workers=b) as executor:
                        slot_res = list(executor.map(lambda _: query_slot(prompt_text, n_predict=35), range(b)))
                t_end = time.time()
                
                # Check for errors
                if not all(s["success"] for s in slot_res):
                    err_msg = next(s["error"] for s in slot_res if not s["success"])
                    print(f"    Ctx target {plen}: Skipped ({err_msg})")
                    continue
                
                wall_time = t_end - t_start
                vram_now = get_vram_usage()
                
                actual_prompt_tok = slot_res[0]["tokens_evaluated"]
                total_gen_tok = sum(s["tokens_predicted"] for s in slot_res)
                avg_ttft = sum(s["ttft_ms"] for s in slot_res) / b
                avg_prefill_tps = sum(s["prefill_tps"] for s in slot_res) / b
                avg_stream_tps = sum(s["decode_tps"] for s in slot_res) / b
                agg_tps = total_gen_tok / wall_time
                
                # Physics Calculations:
                # Arithmetic intensity (FLOPs / Byte) for batch B:
                arith_intensity = (2.0 * MODEL_PARAMS * b) / (MODEL_WEIGHT_SIZE_GB * 1e9)
                
                # Effective model weight bandwidth achieved:
                eff_bw_gbs = (agg_tps / b) * MODEL_WEIGHT_SIZE_GB
                bw_util_pct = (eff_bw_gbs / THEORETICAL_GPU_BW_GBS) * 100.0
                
                # Active computational throughput (TFLOPs):
                active_tflops = (2.0 * MODEL_PARAMS * agg_tps) / 1e12
                
                # Bottleneck Classification:
                if b <= 2:
                    bottleneck = "GDDR6 Memory Bandwidth Bound"
                elif b <= 6:
                    bottleneck = "Memory-to-Compute Transition Zone"
                else:
                    bottleneck = "Tensor Core / Compute Bound"
                
                point = {
                    "batch_size": b,
                    "prompt_target": plen,
                    "prompt_tokens": actual_prompt_tok,
                    "gen_tokens_per_stream": slot_res[0]["tokens_predicted"],
                    "total_gen_tokens": total_gen_tok,
                    "wall_time_s": round(wall_time, 3),
                    "ttft_ms": round(avg_ttft, 2),
                    "prefill_tps": round(avg_prefill_tps, 2),
                    "stream_decode_tps": round(avg_stream_tps, 2),
                    "aggregate_decode_tps": round(agg_tps, 2),
                    "vram_used_mib": vram_now,
                    "vram_util_pct": round((vram_now / TOTAL_VRAM_MIB) * 100.0, 1),
                    "arithmetic_intensity": round(arith_intensity, 2),
                    "effective_bw_gbs": round(eff_bw_gbs, 2),
                    "bw_saturation_pct": round(bw_util_pct, 2),
                    "compute_tflops": round(active_tflops, 2),
                    "bottleneck": bottleneck
                }
                results.append(point)
                print(f"    Ctx: {actual_prompt_tok:>4} | TTFT: {avg_ttft:>6.1f}ms | Single: {avg_stream_tps:>5.1f} t/s | Agg: {agg_tps:>6.1f} t/s | BW: {eff_bw_gbs:>5.1f} GB/s ({bw_util_pct:>4.1f}%) | {bottleneck}")
                time.sleep(0.3)
                
        except Exception as e:
            print(f"  FAILED config b={b}: {e}")
        finally:
            if proc:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            time.sleep(1.5)

    # PHASE 2: VRAM Capacity Saturation & OOM Cliff
    print("\n--- PHASE 2: VRAM CAPACITY & CONTEXT CEILING CLIFF ---")
    vram_cliff_results = []
    stress_contexts = [8192, 16384, 24576, 32768, 40960, 49152]
    
    for ctx in stress_contexts:
        print(f"  Attempting to allocate Context Size = {ctx} tokens (parallel=4)...")
        p = None
        try:
            p = run_server(parallel=4, ctx_size=ctx)
            vram_ctx = get_vram_usage()
            print(f"    -> ctx={ctx:>5} ALLOCATED: {vram_ctx} MiB / {TOTAL_VRAM_MIB} MiB ({vram_ctx/TOTAL_VRAM_MIB*100:.1f}%)")
            vram_cliff_results.append({
                "ctx_size": ctx,
                "vram_mib": vram_ctx,
                "vram_pct": round(vram_ctx/TOTAL_VRAM_MIB*100, 1),
                "status": "Allocated Successfully"
            })
        except Exception as e:
            print(f"    -> ctx={ctx:>5} FAILED (VRAM Capacity Cliff Reached / OOM): {e}")
            vram_cliff_results.append({
                "ctx_size": ctx,
                "vram_mib": TOTAL_VRAM_MIB,
                "vram_pct": 100.0,
                "status": "OOM / Hardware Limit Exceeded"
            })
            break
        finally:
            if p:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()
            time.sleep(1.5)

    # Save complete dataset
    out_file = "/home/rishi/Desktop/tmp/optimise/gpu_3d_sweep_results.json"
    full_payload = {
        "device": "NVIDIA GeForce RTX 4070 Laptop GPU (8GB GDDR6, 256 GB/s)",
        "model": "Qwen 3.5 9B (Q4_K_M, 5.24 GB weights)",
        "offload": "0 CPU offload (100% GPU VRAM)",
        "sweep_data": results,
        "vram_cliff_data": vram_cliff_results
    }
    with open(out_file, "w") as f:
        json.dump(full_payload, f, indent=2)
    print(f"\n[DONE] Saved complete empirical results to {out_file}")

if __name__ == "__main__":
    main()
