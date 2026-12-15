"""Exercise the exported C interface against the section 3.8 fixture."""
from ctypes import CDLL, POINTER, c_double, c_int, c_size_t, c_ubyte, c_uint64, c_void_p
from math import isclose, isnan
from pathlib import Path
import sys


def verify(folder: Path) -> None:
    lib = CDLL(str(folder.resolve() / "engine.dll"))
    lib.rebuild03_create.argtypes = [c_uint64, c_int]
    lib.rebuild03_create.restype = c_void_p
    lib.rebuild03_step.argtypes = [c_void_p, POINTER(c_ubyte), c_size_t]
    lib.rebuild03_observe.argtypes = [c_void_p, POINTER(c_double), c_size_t]
    lib.rebuild03_report.argtypes = [c_void_p, POINTER(c_double), c_size_t]
    lib.rebuild03_destroy.argtypes = [c_void_p]
    lib.rebuild03_destroy.restype = None

    layout = (c_ubyte * 704).from_buffer_copy((folder / "reference.bin").read_bytes())
    obs = (c_double * 7016)()
    report = (c_double * 7)()
    env = lib.rebuild03_create(17, 4)
    assert env
    try:
        assert lib.rebuild03_step(env, layout, 703) == -1
        previous = []
        arrivals = 0
        for m in range(5):
            n = lib.rebuild03_observe(env, obs, len(obs))
            assert n == min(8 * m, 24)
            assert all(isnan(x) for x in obs[n * 256:6144])
            assert lib.rebuild03_report(env, report, 7) == 0
            assert report[0] == 7200 * m and isnan(report[6])
            assert report[1] == report[2] + report[3]
            if m:
                assert list(layout) == obs[6144:6848]
                assert obs[2048:n * 256] == previous[:4096]
                assert isclose(sum(obs[:2048]) * 900, report[1] - arrivals)
            print(f"t={report[0]:.0f} valid_bins={n} arrived={report[1]:.0f} "
                  f"pending={report[3]:.0f}", flush=True)
            previous = obs[:n * 256]
            arrivals = report[1]
            status = lib.rebuild03_step(env, layout, len(layout))
            assert status == (1 if m == 4 else 0)
        assert lib.rebuild03_report(env, report, 7) == 1
        assert report[1] == arrivals == report[2] and report[3] == report[5] == 0
        assert report[6] == report[4] / arrivals
        print(f"PASS DLL rolling history, settled at {report[0]:.9f} s")
    finally:
        lib.rebuild03_destroy(env)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
