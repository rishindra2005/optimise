import os
import sys
import time
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SERVER_BIN = "/home/rishi/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.56.0/llama-server"
LIB_PATH = "/home/rishi/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.56.0:/home/rishi/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1"
MODEL_PATH = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
PORT = 8095
HOST = "127.0.0.1"

# Theoretical maximums
THEORETICAL_GPU_BW_GBS = 256.0   # RTX 4070 Laptop GDDR6 (128-bit @ 16 Gbps)
THEORETICAL_CPU_BW_GBS = 120.0   # LPDDR5X-7500 (128-bit)
MODEL_WEIGHT_SIZE_GB = 5.24      # In-memory weight size (Q4_K_M)

def get_vram_usage():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True
        )
        return int(out.strip().split("\n")[0])
    except Exception:
        return 0

def wait_for_server(timeout=30):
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

def query_slot(prompt, n_predict=40):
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
    with urllib.request.urlopen(req, timeout=60) as resp:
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
        "tokens_evaluated": tokens_evaluated,
        "tokens_predicted": tokens_predicted,
        "ttft_ms": t_prompt_ms,
        "prefill_tps": prefill_tps,
        "decode_tps": tps,
        "wall_time": t1 - t0
    }

def run_server(ngl, parallel, ctx_size=4096):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = LIB_PATH
    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "-ngl", str(ngl),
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
    if not wait_for_server(30):
        proc.kill()
        raise RuntimeError(f"Server failed to start for ngl={ngl}, parallel={parallel}")
    return proc

def generate_prompt_of_length(target_tokens):
    # Base text block ~ 100 tokens
    block = "Modern high performance computing architectures rely heavily on memory hierarchy design, including multi-level cache subsystems, unified memory architectures, high bandwidth memory interfaces, and vector processing units. "
    repetitions = max(1, target_tokens // 25)
    return f"Summarize the key architectural concepts in this technical passage:\n" + (block * repetitions)

def classify_bottleneck(ngl, parallel, decode_tps, agg_tps):
    if ngl == 0:
        return "CPU-LPDDR5X Memory Bandwidth Bound"
    elif ngl < 32:
        return "PCIe Host-Device Latency & Transfer Bound"
    else: # ngl == 32 (100% GPU)
        if parallel == 1:
            return "GPU GDDR6 Memory Bandwidth Bound"
        else:
            return "GPU Tensor Core / Compute Bound"

def main():
    results = []
    
    # 3D parameter grid:
    # Dim 1: Offloading (ngl): 0 (CPU), 8 (25% GPU), 16 (50% GPU), 24 (75% GPU), 32 (100% GPU)
    # Dim 2: Concurrency / Batch (parallel): 1, 2, 4
    # Dim 3: Prompt / Context Length: 64, 512, 1536 tokens
    
    ngl_values = [0, 8, 16, 24, 32]
    parallel_values = [1, 2, 4]
    prompt_lengths = [64, 512, 1536]
    
    print("=" * 80)
    print("STARTING 3D SYSTEMATIC BOTTLENECK EXPERIMENT ON QWEN 3.5 9B")
    print(f"Hardware: Ryzen AI 9 HX 370 + RTX 4070 Laptop (8GB GDDR6, 256 GB/s)")
    print(f"Sweeping Offload ({ngl_values}) x Batch ({parallel_values}) x Context ({prompt_lengths})")
    print("=" * 80)
    
    total_configs = len(ngl_values) * len(parallel_values)
    config_idx = 0
    
    for ngl in ngl_values:
        for par in parallel_values:
            config_idx += 1
            print(f"\n[{config_idx}/{total_configs}] Launching Server: NGL={ngl}/32 layers | Parallel Slots={par} ...")
            proc = None
            try:
                proc = run_server(ngl, par, ctx_size=4096)
                vram_mb = get_vram_usage()
                print(f"  -> Server ready! Active VRAM Usage: {vram_mb} MiB")
                
                # Test across the 3 context lengths
                for plen in prompt_lengths:
                    prompt_text = generate_prompt_of_length(plen)
                    
                    t_start = time.time()
                    if par == 1:
                        slot_res = [query_slot(prompt_text, n_predict=35)]
                    else:
                        with ThreadPoolExecutor(max_workers=par) as ex:
                            slot_res = list(ex.map(lambda _: query_slot(prompt_text, n_predict=35), range(par)))
                    t_end = time.time()
                    
                    total_wall = t_end - t_start
                    total_gen_toks = sum(s["tokens_predicted"] for s in slot_res)
                    avg_ttft = sum(s["ttft_ms"] for s in slot_res) / par
                    avg_prefill_tps = sum(s["prefill_tps"] for s in slot_res) / par
                    avg_decode_tps = sum(s["decode_tps"] for s in slot_res) / par
                    agg_tps = total_gen_toks / total_wall
                    
                    # Calculate effective memory bandwidth utilized
                    # If GPU offloaded: model weights (GB) * tokens/s = GB/s
                    # For ngl fractions:
                    gpu_fraction = ngl / 32.0
                    eff_bw_gbs = agg_tps * (MODEL_WEIGHT_SIZE_GB * gpu_fraction if gpu_fraction > 0 else MODEL_WEIGHT_SIZE_GB)
                    bw_pct = (eff_bw_gbs / (THEORETICAL_GPU_BW_GBS if gpu_fraction > 0.5 else THEORETICAL_CPU_BW_GBS)) * 100.0
                    
                    bottleneck = classify_bottleneck(ngl, par, avg_decode_tps, agg_tps)
                    
                    point_data = {
                        "ngl": ngl,
                        "offload_pct": (ngl / 32.0) * 100.0,
                        "parallel": par,
                        "prompt_tokens_target": plen,
                        "prompt_tokens_actual": slot_res[0]["tokens_evaluated"],
                        "vram_mb": vram_mb,
                        "ttft_ms": round(avg_ttft, 2),
                        "prefill_tps": round(avg_prefill_tps, 2),
                        "stream_decode_tps": round(avg_decode_tps, 2),
                        "aggregate_tps": round(agg_tps, 2),
                        "effective_bw_gbs": round(eff_bw_gbs, 2),
                        "bw_utilization_pct": round(bw_pct, 2),
                        "bottleneck": bottleneck
                    }
                    results.append(point_data)
                    print(f"    Ctx ~{point_data['prompt_tokens_actual']:<4} | TTFT: {point_data['ttft_ms']:>6.1f}ms | Single TPS: {point_data['stream_decode_tps']:>5.1f} | Agg TPS: {point_data['aggregate_tps']:>5.1f} | {bottleneck}")
                    
            except Exception as e:
                print(f"  FAILED config ngl={ngl}, par={par}: {e}")
            finally:
                if proc:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    time.sleep(1.5)
                    
    # Save results to json
    out_file = "/home/rishi/Desktop/tmp/optimise/experiment_results_3d.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved {len(results)} experimental data points to {out_file}")

if __name__ == "__main__":
    main()
