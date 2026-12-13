"""One live, bounded urban engine. CPU work, service, rates and clocks are unchanged."""
import ctypes as ct
from hashlib import sha256
import os

import numpy as np

from .environment_b_pair import ROW, require
from .prototype_build import bind

# Same packed P7 ABI as native_bridge. That module loads a *different* DLL at import.
SAMPLE = np.dtype([("obs", "<f4", 768), ("next_obs", "<f4", 768),
                   ("mask", "u1", 32), ("next_mask", "u1", 32),
                   ("action", "<i4"), ("reward", "<f4")] +
                  [(k, "<i4") for k in ("terminal", "stage", "owner", "policy_version",
                                          "dispatch_period", "timed_out")])


def enable_collection(out):
    """Private probe build only. A wireless expiry has no preceding S decision."""
    kernel = out/"native_exact.cpp"
    source = kernel.read_bytes()
    call = b"finish_stage_sample(rid,now,true);"
    require(source.count(call) == 1 and b"int original_resource=r.active_res;" in source,
            "Changed cancellation site")
    kernel.write_bytes(source.replace(call, b"""if(original_resource<136){
    finish_stage_sample(rid,now,true);
  } else if(r.stage!=0 || stage_pending.count(rid)){
    throw runtime_error("unexpected wireless action");
  }"""))
    # Retain the stock signed terminal callback. Never serialize an address.
    with (out/"environment_b_probe.cpp").open("ab") as file:
        file.write(b"""
extern "C" FAST_API int urban_receipts(void *x, double *ends, int count) {
    bool bad=ledger.bad;
    if(ends) {
        if(ledger.ends || count<=0) return -1;
        ledger={ends,count,false};
        fast_set_callbacks(x,nullptr,terminal);
    } else {
        fast_set_callbacks(x,nullptr,nullptr);
        ledger={};
    }
    return bad ? -1 : 0;
}
""")


def bind_live(lib):
    bind(lib)
    p, i, d, u = ct.c_void_p, ct.c_int, ct.c_double, ct.c_uint64
    signatures = {
        "fast_create": (p, i), "fast_use_bounded": (i, p), "fast_destroy": (None, p),
        "fast_restore_state": (i, p, ct.c_char_p), "fast_save_state": (i, p, ct.c_char_p),
        "fast_set_layout": (i, p, p), "fast_set_native_s24": (i, p, p, i, ct.c_float, ct.c_uint),
        "fast_set_s_resource_prior": (None, p, i), "fast_set_work_rates": (i, p, p),
        "fast_set_training_clock": (None, p, i, i), "fast_now": (d, p),
        "fast_advance": (i, p, d), "fast_add_arrivals": (i, p, p, i),
        "fast_verify": (i, p, p, p), "fast_active": (i, p), "fast_decisions": (u, p),
        "fast_score": (i, p, i, p), "fast_drain_samples": (i, p, p, i),
        "fast_pending_stages": (u, p), "fast_sample_size": (i,),
        "eb_observe": (i, p, p, p), "urban_receipts": (i, p, p, i),
    }
    for name in ("observed", "terminal", "timeout"):
        signatures["fast_total_stage_"+name] = (u, p)
    for name, (result, *args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    require(lib.fast_sample_size() == SAMPLE.itemsize and ROW.itemsize == 32, "Native ABI")


def weights(s):
    sd = s.online.state_dict()
    w = np.concatenate([sd[layer+"."+field].detach().numpy().ravel()
                        for layer in ("encoder.0", "encoder.2", "advantage.0", "advantage.2")
                        for field in ("weight", "bias")])
    require(w.shape == (14081,) and w.dtype == np.float32, "Wrong S network")
    return w


class Engine:
    """One active instance per thread. Shared arrays survive native checkpoint restore."""
    def __init__(self, lib, n):
        self.lib = lib
        self.ends = np.zeros(n)
        self.nodes = np.zeros((n, 3), np.uint8)
        self.ticks = np.zeros((n, 3, 2))
        self.handle = None
        self.drained = None

    def _call(self, name, *args):
        require(getattr(self.lib, name)(self.handle, *args) == 0, "Native error: "+name)

    def _attach(self):
        self._call("urban_receipts", self.ends.ctypes.data, len(self.ends))
        self.lib.eb_bind(self.ticks.ctypes.data, self.nodes.ctypes.data, len(self.ends))

    def __enter__(self):
        self.handle = self.lib.fast_create(0)
        require(self.handle, "Native allocation")
        try:
            self._call("fast_use_bounded")
            self._attach()
        except BaseException:
            self.lib.fast_destroy(self.handle)
            raise
        return self

    def __exit__(self, *exc):
        try:
            self.lib.eb_bind(None, None, 0)
            self._call("urban_receipts", None, 0)
        finally:
            self.lib.fast_destroy(self.handle)
            self.handle = None

    def checkpoint(self, path, restore=False):
        require(restore == path.is_file(), "Checkpoint collision or missing physical state")
        self._call("urban_receipts", None, 0)
        try:
            self._call("fast_restore_state" if restore else "fast_save_state", os.fsencode(path))
        finally:
            self._attach()

    def observe(self):
        mask = np.empty((28, 32), np.uint8)
        state = np.empty((168, 5))
        self._call("eb_observe", state.ctypes.data, mask.ctypes.data)
        return state, mask.astype(bool)

    def install(self, layout, w, period, s_version, epsilon=0., seed=0):
        x = np.ascontiguousarray(layout, dtype=np.uint8)
        require(x.shape == (28, 32) and layout.dtype == bool and w.dtype == np.float32
                and w.flags.c_contiguous and w.shape == (14081,) and np.isfinite(w).all()
                and self.time == period*7200 and 0 <= epsilon <= 1, "Bad policy upload")
        if not period or not np.array_equal(self.observe()[1], layout):
            self._call("fast_set_layout", x.ctypes.data)
        self._call("fast_set_native_s24", w.ctypes.data, len(w), epsilon, seed)
        self.lib.fast_set_s_resource_prior(self.handle, 1)
        self.lib.fast_set_training_clock(self.handle, s_version, period)
        np.testing.assert_array_equal(self.observe()[1], layout)

    def rates(self, rate):
        rate = np.ascontiguousarray(rate, dtype=np.float64)
        require(rate.shape == (28,) and np.isfinite(rate).all(), "Stage demand shape")
        self._call("fast_set_work_rates", rate.ctypes.data)

    @property
    def time(self):
        return self.lib.fast_now(self.handle)

    def advance(self, rows, end_seconds):
        require(rows.dtype == ROW and rows.ndim == 1 and rows.flags.c_contiguous
                and (not len(rows) or (0 <= rows["id"].min() and rows["id"].max() < len(self.ends)
                                      and rows["t"].min() >= self.time and rows["t"].max() < end_seconds)),
                "Bad input or clock")
        if len(rows):
            self._call("fast_add_arrivals", rows.ctypes.data, len(rows))
        self._call("fast_advance", end_seconds)
        require(self.time == end_seconds, "Unreached clock")

    def active(self):
        return self.lib.fast_active(self.handle)

    def verify(self):
        work, cap = ct.c_double(), ct.c_double()
        self._call("fast_verify", ct.byref(work), ct.byref(cap))
        return work.value, cap.value

    def score(self, t):
        data = np.zeros(1, dtype=[("n", "<i4"), ("done", "<i4"), ("expired", "<i4"),
                                 ("pending", "<i4"), ("penalty", "<f8")])
        self._call("fast_score", t, data.ctypes.data)
        return data[0].tolist()

    def stage_counters(self):
        return dict(observed=self.lib.fast_total_stage_observed(self.handle),
                    terminal=self.lib.fast_total_stage_terminal(self.handle),
                    timed_out=self.lib.fast_total_stage_timeout(self.handle))

    def drain_samples24(self):
        memory = np.empty(4096, dtype=SAMPLE)
        n = self.lib.fast_drain_samples(self.handle, memory.ctypes.data, memory.nbytes)
        require(0 <= n <= len(memory), "Stage reservoir overflow")
        a = memory[:n]
        self.drained = a.copy()
        return unpack(a), dict(selected=n, sha256=sha256(a).hexdigest(),
                               pending_stages=self.lib.fast_pending_stages(self.handle))


def unpack(a):
    require(a.dtype == SAMPLE and a.ndim == 1, "Malformed S experience")
    return [dict(obs=s["obs"].reshape(32, 24).copy(), next_obs=s["next_obs"].reshape(32, 24).copy(),
                     mask=s["mask"].astype(bool), next_mask=s["next_mask"].astype(bool),
                     **{k: s[k].item() for k in SAMPLE.names[4:]}) for s in a]
