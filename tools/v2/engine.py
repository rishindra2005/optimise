"""ctypes wrapper for build/v2/libq35v2.so"""
import ctypes, os
import numpy as np

LIB = os.environ.get("Q35_LIB", os.path.join(os.path.dirname(__file__), "../../build/v2/libq35v2.so"))


class Engine:
    def __init__(self, B=1, ctx=2048, data="data/v2"):
        self.lib = ctypes.CDLL(LIB)
        L = self.lib
        L.q35_create.restype = ctypes.c_void_p
        L.q35_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        for n in ("q35_destroy",):
            getattr(L, n).argtypes = [ctypes.c_void_p]
        L.q35_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C")
        L.q35_step.argtypes = [ctypes.c_void_p, ip, ip, ip]
        L.q35_step_debug.argtypes = [ctypes.c_void_p, ip, ip, ip, ctypes.c_void_p]
        L.q35_prefill.restype = ctypes.c_int
        L.q35_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int]
        L.q35_bench.restype = ctypes.c_float
        L.q35_bench.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.q35_vram.restype = ctypes.c_size_t
        L.q35_vram.argtypes = [ctypes.c_void_p]
        self.B, self.ctx = B, ctx
        self.h = L.q35_create(data.encode(), B, ctx)
        if not self.h:
            raise RuntimeError("q35_create failed")

    def reset(self, slot=None):
        for s in (range(self.B) if slot is None else [slot]):
            self.lib.q35_reset_slot(self.h, s)

    def step(self, toks, pos):
        t = np.ascontiguousarray(toks, dtype=np.int32)
        p = np.ascontiguousarray(pos, dtype=np.int32)
        o = np.zeros(self.B, dtype=np.int32)
        self.lib.q35_step(self.h, t, p, o)
        return o

    def prefill(self, slot, tokens, start_pos=0):
        """Run prompt tokens through one slot; returns greedy next token."""
        t = np.ascontiguousarray(tokens, dtype=np.int32)
        r = self.lib.q35_prefill(self.h, slot, t, len(t), start_pos)
        if r < 0:
            raise ValueError("prefill failed (slot/ctx range)")
        return r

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
