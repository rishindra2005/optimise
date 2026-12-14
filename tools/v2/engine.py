"""ctypes wrapper for build/v2/libq35v2.so"""
import ctypes, os
import numpy as np

LIB = os.environ.get("Q35_LIB", os.path.join(os.path.dirname(__file__), "../../build/v2/libq35v2.so"))


class KVFull(RuntimeError):
    """Raised when a slot's position is past ctx or the shared KV pool has no free page; .slot says which."""

    def __init__(self, slot):
        super().__init__(f"slot {slot}: KV pool exhausted or position >= ctx")
        self.slot = slot


class Engine:
    def __init__(self, B=1, ctx=2048, data="data/v2", kv_tokens=0):
        self.lib = ctypes.CDLL(LIB)
        L = self.lib
        L.q35_create.restype = ctypes.c_void_p
        L.q35_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.q35_step.restype = ctypes.c_int
        L.q35_step_n.restype = ctypes.c_int
        L.q35_kv_free_tokens.restype = ctypes.c_int
        L.q35_kv_free_tokens.argtypes = [ctypes.c_void_p]
        L.q35_kv_total_tokens.restype = ctypes.c_int
        L.q35_kv_total_tokens.argtypes = [ctypes.c_void_p]
        for n in ("q35_destroy",):
            getattr(L, n).argtypes = [ctypes.c_void_p]
        L.q35_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C")
        L.q35_step.argtypes = [ctypes.c_void_p, ip, ip, ip]
        L.q35_step_n.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ip, ip]
        L.q35_step_debug.argtypes = [ctypes.c_void_p, ip, ip, ip, ctypes.c_void_p]
        L.q35_prefill.restype = ctypes.c_int
        L.q35_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int]
        L.q35_prefill_ex.restype = ctypes.c_int
        L.q35_prefill_ex.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        L.q35_set_sampling.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                                       ctypes.c_ulonglong]
        L.q35_bench.restype = ctypes.c_float
        L.q35_bench.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q35_vram.restype = ctypes.c_size_t
        L.q35_vram.argtypes = [ctypes.c_void_p]
        L.q35_spec_step.restype = ctypes.c_int
        L.q35_spec_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ip, ctypes.c_int, ip, ip]
        L.q35_spec_info.restype = ctypes.c_int
        L.q35_spec_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.B, self.ctx = B, ctx
        self.h = L.q35_create(data.encode(), B, ctx, kv_tokens)
        if not self.h:
            raise RuntimeError("q35_create failed")

    def reset(self, slot=None):
        for s in (range(self.B) if slot is None else [slot]):
            self.lib.q35_reset_slot(self.h, s)

    def step(self, toks, pos, n=None):
        """Decode step; n = number of leading slots to compute (default all B)."""
        t = np.ascontiguousarray(toks, dtype=np.int32)
        p = np.ascontiguousarray(pos, dtype=np.int32)
        o = np.zeros(self.B, dtype=np.int32)
        rc = self.lib.q35_step_n(self.h, self.B if n is None else int(n), t, p, o)
        if rc:
            raise KVFull(-rc - 1)
        return o

    RMAX = 5

    def spec_step(self, toks, pos, n=None, k=-1):
        """Speculative step (MTP drafts + verify) for slots [0, n); k=-1 picks the draft count automatically.
        Returns a list (one per slot, B entries) of emitted token lists: each has 1..k+1 tokens, and its last token
        is the next input at position pos + len.  Output is identical to plain decoding."""
        t = np.ascontiguousarray(toks, dtype=np.int32)
        p = np.ascontiguousarray(pos, dtype=np.int32)
        out = np.zeros(self.B * self.RMAX, dtype=np.int32)
        cnt = np.zeros(self.B, dtype=np.int32)
        rc = self.lib.q35_spec_step(self.h, self.B if n is None else int(n), t, p, int(k), out, cnt)
        if rc:
            raise KVFull(-rc - 1)
        return [list(out[b * self.RMAX: b * self.RMAX + cnt[b]]) if cnt[b] else [] for b in range(self.B)]

    def spec_info(self):
        """-> (has_mtp, last_k, acceptance estimates per draft position)"""
        a = np.zeros(4, dtype=np.float32)
        k = ctypes.c_int(0)
        has = self.lib.q35_spec_info(self.h, a.ctypes.data, ctypes.byref(k))
        return bool(has), k.value, a.tolist()

    def kv_free(self):
        return self.lib.q35_kv_free_tokens(self.h)

    def kv_total(self):
        return self.lib.q35_kv_total_tokens(self.h)

    def prefill(self, slot, tokens, start_pos=0):
        """Run prompt tokens through one slot; returns greedy next token."""
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        r = self.lib.q35_prefill(self.h, slot, t, len(t), start_pos)
        if r == -2:
            raise KVFull(slot)
        if r < 0:
            raise ValueError("prefill failed (slot/ctx range)")
        return r

    def prefill_logits(self, slot, tokens, start_pos=0):
        """Prefill and return (next_token, logits[n][248320] float32) for every prompt position."""
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        lg = np.empty((len(t), 248320), dtype=np.float32)
        r = self.lib.q35_prefill_ex(self.h, slot, t, len(t), start_pos, lg.ctypes.data)
        if r < 0:
            raise ValueError("prefill failed (slot/ctx range)")
        return r, lg

    def set_sampling(self, slot, temperature=0.0, top_k=0, top_p=1.0, seed=0):
        """temperature <= 0 -> greedy. top_k 0 = off, top_p >= 1 = off."""
        self.lib.q35_set_sampling(self.h, slot, float(temperature), int(top_k), float(top_p), int(seed) & (2**64 - 1))

    def step_debug(self, toks, pos):
        t = np.ascontiguousarray(toks, dtype=np.int32)
        p = np.ascontiguousarray(pos, dtype=np.int32)
        o = np.zeros(self.B, dtype=np.int32)
        hid = np.zeros((32, self.B, 4096), dtype=np.float32)
        self.lib.q35_step_debug(self.h, t, p, o, hid.ctypes.data)
        return o, hid

    def bench(self, iters=20):
        return self.lib.q35_bench(self.h, iters)

    def vram(self):
        return self.lib.q35_vram(self.h)

    def close(self):
        if self.h:
            self.lib.q35_destroy(self.h)
            self.h = None
