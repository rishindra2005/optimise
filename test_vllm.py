import os
import time
from vllm import LLM, SamplingParams

model_path = "/home/rishi/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
tokenizer_path = "Qwen/Qwen3.5-9B"

print("--- Initializing vLLM ---")
t0 = time.time()
try:
    llm = LLM(
        model=model_path,
        tokenizer=tokenizer_path,
        gpu_memory_utilization=0.85,
        max_model_len=2048,
        trust_remote_code=True,
        enforce_eager=True,
    )
    print(f"vLLM initialized in {time.time() - t0:.2f}s")
    
    prompts = [
        "Explain quantum computing in two sentences.",
        "What is the capital of France and what is it famous for?",
        "Write a Python function to check if a number is prime.",
        "Summarize why memory bandwidth matters for LLM inference.",
    ]
    
    sampling_params = SamplingParams(max_tokens=64, temperature=0.7)
    
    # 1. Single prompt test
    print("\n--- Test 1: Single Request (Batch size = 1) ---")
    t_start = time.time()
    outputs = llm.generate(prompts[:1], sampling_params)
    t_single = time.time() - t_start
    num_tokens = len(outputs[0].outputs[0].token_ids)
    print(f"Generated {num_tokens} tokens in {t_single:.3f}s -> {num_tokens/t_single:.2f} tok/s")
    print("Output:", outputs[0].outputs[0].text.strip()[:100], "...")
    
    # 2. Batched prompt test
    print("\n--- Test 2: Batched Requests (Batch size = 4) ---")
    t_start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    t_batch = time.time() - t_start
    total_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
    print(f"Batch=4: Generated {total_tokens} total tokens across 4 requests in {t_batch:.3f}s")
    print(f"Total Batched Throughput: {total_tokens/t_batch:.2f} tok/s")
    for i, out in enumerate(outputs):
        print(f" [Request {i+1}] ({len(out.outputs[0].token_ids)} tokens): {out.outputs[0].text.strip()[:60]}...")
        
except Exception as e:
    import traceback
    traceback.print_exc()
