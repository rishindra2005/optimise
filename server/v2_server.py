#!/usr/bin/env python3
"""
OpenAI-compatible server for the Qwen3.5-9B v2 CUDA engine (src/v2) with continuous batching.

One scheduler thread owns the engine. Each iteration it
  1. admits waiting requests into free slots (reset slot state, batched prefill of the prompt),
  2. runs one decode step for all B slots (a single CUDA graph),
  3. streams each active slot's new token to its request and frees finished slots.

Sampling: temperature / top_p / top_k / seed per request (temperature 0 = greedy). Parameters left
out default to Qwen's recommended non-thinking settings (temperature 0.7, top_p 0.8, top_k 20).

KV cache: one shared paged pool (8-bit by default, Q35_KV=bf16 for exact) sized to free VRAM. A request is
admitted only when its worst case (prompt + max_tokens) fits in the unreserved part of the pool, so running
requests never run out of KV pages; per-request context is capped at Q35_CTX.

Run:  .venv/bin/python server/v2_server.py            (env: Q35_B=16 Q35_CTX=4096 Q35_MTP=1 PORT=8010)

Profiles (RTX 4070 Laptop 8 GB, int8 KV; KV tokens are shared by all running requests):
  default  Q35_B=16 (MTP on)    ~85 tok/s for one user, ~770 tok/s at 16 users, ~34k KV tokens
  short    Q35_B=32 (MTP on)    ~940 tok/s at 32 users (256-token replies), ~10k KV tokens
  long     Q35_B=32 Q35_MTP=0   ~38k KV tokens for many long conversations, ~860 tok/s at 32 users
  1 user   Q35_B=1              ~90 tok/s, up to 60k context (88k with Q35_MTP=0)
"""
import asyncio
import json
import os
import sys
import threading
import time
import uuid
from collections import deque
from typing import List, Optional, Union

import random

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "v2"))
from engine import Engine, KVFull  # noqa: E402

KV_PAGE = 16


def kv_need(n_prompt, max_tokens):
    """Worst-case KV tokens for a request (+4 for speculative draft rows), rounded up to whole pages."""
    return -(-(n_prompt + max_tokens + 4) // KV_PAGE) * KV_PAGE

HF_SNAPSHOT = os.environ.get(
    "Q35_TOKENIZER",
    "/home/rishi/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")
MODEL_NAME = "qwen3.5-9b-v2"
EOS = {248044, 248046}
DEFAULT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


class Request:
    def __init__(self, ids, max_tokens, loop, sampling):
        self.id = uuid.uuid4().hex[:24]
        self.sampling = sampling  # (temperature, top_k, top_p, seed)
        self.ids = ids
        self.max_tokens = max_tokens
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self.out: List[int] = []
        self.finish_reason: Optional[str] = None
        self.t_submit = time.time()
        self.t_first: Optional[float] = None

    def emit(self, item):
        self.loop.call_soon_threadsafe(self.queue.put_nowait, item)


class Scheduler(threading.Thread):
    def __init__(self, B, ctx):
        super().__init__(daemon=True)
        self.E = Engine(B=B, ctx=ctx, data=os.path.join(ROOT, "data", "v2"))
        self.B, self.ctx = B, ctx
        self.waiting: deque = deque()
        self.cv = threading.Condition()
        self.slots: List[Optional[Request]] = [None] * B
        self.reserved = [0] * B
        # idle slots inside a batch bucket sit at position 0 and hold one KV page each (not reserved)
        self.kv_total = self.E.kv_total() - B * KV_PAGE
        # MTP speculative decoding (identical output; draft count chosen per step from batch size + acceptance)
        self.spec = self.E.spec_info()[0] and os.environ.get("Q35_SPEC", "1") != "0"
        self.cur = np.zeros(B, dtype=np.int32)
        self.pos = np.zeros(B, dtype=np.int32)
        self.stats = {"steps": 0, "generated": 0, "prefill_tokens": 0, "decode_s": 0.0, "prefill_s": 0.0,
                      "requests": 0}

    def submit(self, req: Request):
        with self.cv:
            self.waiting.append(req)
            self.cv.notify()

    def _finish(self, b, reason):
        req = self.slots[b]
        req.finish_reason = reason
        req.emit(None)
        self.slots[b] = None
        self.reserved[b] = 0
        self.E.reset(b)                 # release KV pages now, not when the slot is reused
        self.cur[b], self.pos[b] = 0, 0
        self.E.set_sampling(b, 0.0)  # idle slots stay greedy so all-greedy steps use the fused-argmax graph
        self.stats["requests"] += 1

    def _admit(self):
        for b in range(self.B):
            if self.slots[b] is not None:
                continue
            with self.cv:
                if not self.waiting:
                    return
                need = kv_need(len(self.waiting[0].ids), self.waiting[0].max_tokens)
                if sum(self.reserved) + need > self.kv_total:
                    return  # FIFO: wait until running requests release KV pages
                req = self.waiting.popleft()
            self.reserved[b] = need
            ids = req.ids
            self.E.reset(b)
            self.E.set_sampling(b, *req.sampling)
            t = time.time()
            if len(ids) > 1:
                self.E.prefill(b, ids[:-1], 0)
            self.stats["prefill_s"] += time.time() - t
            self.stats["prefill_tokens"] += len(ids) - 1
            self.cur[b] = ids[-1]
            self.pos[b] = len(ids) - 1
            self.slots[b] = req

    def run(self):
        while True:
            with self.cv:
                while not self.waiting and all(s is None for s in self.slots):
                    self.cv.wait()
                if all(s is None for s in self.slots) and self.waiting and \
                        kv_need(len(self.waiting[0].ids), self.waiting[0].max_tokens) > self.kv_total:
                    self.waiting.popleft().emit(None)  # cannot ever fit (guarded in _make_request too)
                    continue
            self._admit()
            t = time.time()
            busy = [b for b, r in enumerate(self.slots) if r is not None]
            if not busy:
                continue
            n_active = busy[-1] + 1
            try:
                if self.spec:
                    emitted = self.E.spec_step(self.cur, self.pos, n_active)
                else:
                    nxt = self.E.step(self.cur, self.pos, n_active)
                    emitted = [[int(t)] for t in nxt]
            except KVFull as e:  # should not happen with reservations; end that request instead of dying
                if self.slots[e.slot] is not None:
                    self._finish(e.slot, "length")
                else:
                    self.E.reset(e.slot)
                    self.cur[e.slot], self.pos[e.slot] = 0, 0
                continue
            self.stats["decode_s"] += time.time() - t
            self.stats["steps"] += 1
            now = time.time()
            for b, req in enumerate(self.slots):
                if req is None:
                    continue
                if req.t_first is None:
                    req.t_first = now
                for tok in emitted[b]:
                    tok = int(tok)
                    if tok in EOS:
                        self._finish(b, "stop")
                        break
                    req.out.append(tok)
                    req.emit(tok)
                    self.stats["generated"] += 1
                    self.cur[b] = tok
                    self.pos[b] += 1
                    if len(req.out) >= req.max_tokens or self.pos[b] >= self.ctx:
                        self._finish(b, "length")
                        break


# ------------------------------------------------------------------------------------------
app = FastAPI(title="Qwen3.5-9B v2 engine")
tokenizer = None
sched: Optional[Scheduler] = None


class CompletionRequest(BaseModel):
    model: Optional[str] = MODEL_NAME
    prompt: Union[str, List[int]]
    max_tokens: int = 256
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    seed: Optional[int] = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = MODEL_NAME
    messages: List[ChatMessage]
    max_tokens: int = 512
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    seed: Optional[int] = None
    enable_thinking: bool = False


def _sampling(body):
    t = DEFAULT_SAMPLING["temperature"] if body.temperature is None else body.temperature
    p = DEFAULT_SAMPLING["top_p"] if body.top_p is None else body.top_p
    k = DEFAULT_SAMPLING["top_k"] if body.top_k is None else body.top_k
    if t < 0 or not (0 < p <= 1) or k < 0:
        raise HTTPException(400, "need temperature >= 0, 0 < top_p <= 1, top_k >= 0")
    seed = random.getrandbits(63) if body.seed is None else body.seed
    return (float(t), int(k), float(p), int(seed))


def _make_request(ids, max_tokens, sampling):
    if not ids:
        raise HTTPException(400, "empty prompt")
    limit = min(sched.ctx, sched.kv_total)
    if len(ids) >= limit:
        raise HTTPException(400, f"prompt has {len(ids)} tokens; context limit is {limit}")
    max_tokens = max(1, min(max_tokens, limit - len(ids)))
    req = Request(ids, max_tokens, asyncio.get_running_loop(), sampling)
    sched.submit(req)
    return req


async def _text_stream(req: Request):
    """Yields incremental text pieces, holding back incomplete UTF-8 sequences."""
    sent = ""
    while True:
        tok = await req.queue.get()
        if tok is None:
            break
        text = tokenizer.decode(req.out)
        if text.endswith("�"):
            continue
        if len(text) > len(sent):
            yield text[len(sent):]
            sent = text
    text = tokenizer.decode(req.out)
    if len(text) > len(sent):
        yield text[len(sent):]


def _usage(req):
    return {"prompt_tokens": len(req.ids), "completion_tokens": len(req.out),
            "total_tokens": len(req.ids) + len(req.out)}


@app.get("/health")
def health():
    return {"status": "ok", "batch_slots": sched.B, "ctx": sched.ctx, "kv_pool_tokens": sched.kv_total,
            "kv_reserved_tokens": sum(sched.reserved),
            "active": sum(s is not None for s in sched.slots), "waiting": len(sched.waiting)}


@app.get("/metrics")
def metrics():
    s = dict(sched.stats)
    s["decode_tok_per_s"] = s["generated"] / s["decode_s"] if s["decode_s"] else 0.0
    s["ms_per_step"] = 1000 * s["decode_s"] / s["steps"] if s["steps"] else 0.0
    s["prefill_tok_per_s"] = s["prefill_tokens"] / s["prefill_s"] if s["prefill_s"] else 0.0
    has, k, alpha = sched.E.spec_info()
    s["speculative"] = {"enabled": sched.spec, "last_k": k, "acceptance": [round(x, 3) for x in alpha]}
    return s


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]}


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    ids = body.prompt if isinstance(body.prompt, list) else tokenizer.encode(body.prompt)
    req = _make_request(ids, body.max_tokens, _sampling(body))
    created = int(time.time())
    if body.stream:
        async def sse():
            async for piece in _text_stream(req):
                yield "data: " + json.dumps({"id": "cmpl-" + req.id, "object": "text_completion",
                                             "created": created, "model": MODEL_NAME,
                                             "choices": [{"index": 0, "text": piece, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({"id": "cmpl-" + req.id, "object": "text_completion", "created": created,
                                         "model": MODEL_NAME, "choices": [{"index": 0, "text": "",
                                         "finish_reason": req.finish_reason}], "usage": _usage(req)}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")
    async for _ in _text_stream(req):
        pass
    return {"id": "cmpl-" + req.id, "object": "text_completion", "created": created, "model": MODEL_NAME,
            "choices": [{"index": 0, "text": tokenizer.decode(req.out), "finish_reason": req.finish_reason}],
            "usage": _usage(req)}


@app.post("/v1/chat/completions")
async def chat(body: ChatRequest):
    prompt = tokenizer.apply_chat_template([m.model_dump() for m in body.messages], add_generation_prompt=True,
                                           tokenize=False, enable_thinking=body.enable_thinking)
    req = _make_request(tokenizer.encode(prompt), body.max_tokens, _sampling(body))
    created = int(time.time())
    if body.stream:
        async def sse():
            head = {"id": "chatcmpl-" + req.id, "object": "chat.completion.chunk", "created": created,
                    "model": MODEL_NAME}
            yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                               "finish_reason": None}]}) + "\n\n"
            async for piece in _text_stream(req):
                yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {"content": piece},
                                                                   "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({**head, "choices": [{"index": 0, "delta": {},
                                         "finish_reason": req.finish_reason}], "usage": _usage(req)}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")
    async for _ in _text_stream(req):
        pass
    return {"id": "chatcmpl-" + req.id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": tokenizer.decode(req.out)},
                         "finish_reason": req.finish_reason}], "usage": _usage(req)}


def main():
    global tokenizer, sched
    import uvicorn
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(HF_SNAPSHOT)
    sched = Scheduler(int(os.environ.get("Q35_B", 16)), int(os.environ.get("Q35_CTX", 4096)))
    sched.start()
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8010)),
                log_level="warning")


if __name__ == "__main__":
    main()
