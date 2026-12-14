#!/usr/bin/env python3
"""Decode throughput sweep over batch sizes.
For each B: all slots sit at context position POS (KV-cache length POS+1), one CUDA-graph decode
step is timed with CUDA events (greedy fused-argmax graph and the sampling graph)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Engine

Bs = [int(x) for x in (sys.argv[1:] or "1 2 4 8 16 24 32".split())]
CTX = int(os.environ.get("CTX", 1024))
POS = [int(x) for x in os.environ.get("POS", "128 512").split()]
rows = []
for B in Bs:
    E = Engine(B=B, ctx=CTX)
    r = {"B": B, "vram_gib": round(E.vram() / 2**30, 2)}
    for p in POS:
        E.step(np.zeros(B, np.int32), np.full(B, p, np.int32))   # set positions
        for mode in ("greedy", "sample"):
            for b in range(B):
                E.set_sampling(b, 0.0 if mode == "greedy" else 0.7, 20, 0.8, b)
            E.step(np.zeros(B, np.int32), np.full(B, p, np.int32))
            ms = E.bench(30)
            r[f"{mode}@{p}"] = {"ms": round(ms, 2), "tok_s": round(B * 1000 / ms)}
    E.close()
    rows.append(r)
    print(json.dumps(r), flush=True)
print()
hdr = "| B | VRAM GiB | " + " | ".join(f"{m} ctx {p}: ms / tok/s" for p in POS for m in ("greedy", "sample")) + " |"
print(hdr)
print("|" + "---|" * (2 + 2 * len(POS)))
for r in rows:
    print(f"| {r['B']} | {r['vram_gib']} | " + " | ".join(
        f"{r[f'{m}@{p}']['ms']} / {r[f'{m}@{p}']['tok_s']}" for p in POS for m in ("greedy", "sample")) + " |")
