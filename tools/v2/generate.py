#!/usr/bin/env python3
"""Batched greedy generation with the v2 engine. Each slot runs its own prompt in lockstep:
a slot feeds its prompt tokens one per step (prefill-by-decode), then its own predictions."""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from engine import Engine

HF_SNAPSHOT = "/home/rishi/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
EOS = {248044, 248046}


def chat_prompt(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def generate(E, prompts_ids, max_new, use_prefill=True):
    """Greedy generation for up to E.B prompts in lockstep. Returns (outputs, decode_steps, seconds)."""
    B = E.B
    E.reset()
    n = len(prompts_ids)
    pos = np.zeros(B, dtype=np.int32)
    cur = np.zeros(B, dtype=np.int32)
    out = [[] for _ in range(B)]
    done = [False] * n + [True] * (B - n)
    t0 = time.time()
    if use_prefill:
        for b, ids in enumerate(prompts_ids):
            nxt = E.prefill(b, ids[:-1], 0) if len(ids) > 1 else None
            cur[b], pos[b] = ids[-1], len(ids) - 1
        pending = [[] for _ in range(B)]
    else:
        pending = [list(p[1:]) for p in prompts_ids] + [[]] * (B - n)
        for b, ids in enumerate(prompts_ids):
            cur[b] = ids[0]
    steps = 0
    while not all(done):
        nxt = E.step(cur, pos)
        steps += 1
        for b in range(B):
            if pending[b]:
                cur[b] = pending[b].pop(0)
            else:
                if not done[b]:
                    out[b].append(int(nxt[b]))
                    if nxt[b] in EOS or len(out[b]) >= max_new:
                        done[b] = True
                cur[b] = nxt[b]
            pos[b] = min(pos[b] + 1, E.ctx - 1)
    return out[:n], steps, time.time() - t0


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_SNAPSHOT)
    prompts = sys.argv[1:] or ["What is the capital of France?",
                               "Write a Python function that checks whether a number is prime."]
    B = int(os.environ.get("B", len(prompts)))
    E = Engine(B=B, ctx=int(os.environ.get("CTX", 1024)))
    outs, steps, dt = generate(E, [tok.encode(chat_prompt(p)) for p in prompts], int(os.environ.get("N", 40)))
    for p, o in zip(prompts, outs):
        print(json.dumps({"prompt": p, "output": tok.decode(o)}))
    print(f"{steps} steps in {dt:.1f}s")
