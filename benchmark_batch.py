import urllib.request
import json
import time
from concurrent.futures import ThreadPoolExecutor

BASE_URL = "http://127.0.0.1:8089"

def query_server(prompt, n_predict=100):
    payload = {
        "prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "n_predict": n_predict,
        "temperature": 0.7,
        "stream": False
    }
    req = urllib.request.Request(
        f"{BASE_URL}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    t1 = time.time()
    
    tokens_generated = res.get("tokens_predicted", 0)
    tokens_prompt = res.get("tokens_evaluated", 0)
    timings = res.get("timings", {})
    t_prompt_ms = timings.get("prompt_ms", 0)
    t_predicted_ms = timings.get("predicted_ms", 0)
    
    tps = tokens_generated / (t_predicted_ms / 1000.0) if t_predicted_ms > 0 else 0
    prefill_tps = tokens_prompt / (t_prompt_ms / 1000.0) if t_prompt_ms > 0 else 0
    ttft_ms = t_prompt_ms
    
    return {
        "prompt_tokens": tokens_prompt,
        "gen_tokens": tokens_generated,
        "ttft_ms": ttft_ms,
        "tps": tps,
        "prefill_tps": prefill_tps,
        "wall_time": t1 - t0,
        "content": res.get("content", "").strip()[:50]
    }

print("=== 1. Testing Single Request (Batch = 1) ===")
res1 = query_server("Explain quantum superposition in two sentences.", n_predict=100)
print(f"Prompt Tokens: {res1['prompt_tokens']}, Generated Tokens: {res1['gen_tokens']}")
print(f"TTFT (Prefill): {res1['ttft_ms']:.2f} ms ({res1['prefill_tps']:.2f} tok/s)")
print(f"Decode TPS (Single Stream): {res1['tps']:.2f} tokens/s")
print(f"Total Wall Time: {res1['wall_time']:.2f} s")

print("\n=== 2. Testing Concurrent Requests (Batch = 4 Parallel Slots) ===")
prompts = [
    "Explain quantum superposition in two sentences.",
    "What are the advantages of SSDs over mechanical hard drives?",
    "Write a short Python function to reverse words in a string.",
    "Explain what memory bandwidth is in computer architecture."
]

t_start = time.time()
with ThreadPoolExecutor(max_workers=4) as executor:
    batch_results = list(executor.map(lambda p: query_server(p, n_predict=100), prompts))
t_end = time.time()

total_gen_tokens = sum(r["gen_tokens"] for r in batch_results)
total_prompt_tokens = sum(r["prompt_tokens"] for r in batch_results)
batch_wall_time = t_end - t_start
aggregate_tps = total_gen_tokens / batch_wall_time

print(f"Total Tokens Generated: {total_gen_tokens} tokens across 4 parallel streams")
print(f"Total Wall Time: {batch_wall_time:.2f} s")
print(f"Aggregate Batched Throughput: {aggregate_tps:.2f} tokens/second!")
print(f"Throughput Multiplier vs Single Stream: {aggregate_tps / res1['tps']:.2f}x")

print("\nIndividual Stream Details:")
for i, r in enumerate(batch_results):
    print(f"  Slot {i+1}: {r['gen_tokens']} tokens generated | TTFT: {r['ttft_ms']:.2f} ms | Stream TPS: {r['tps']:.2f} tok/s | Latency: {r['wall_time']:.2f}s")
