"""CPU-only synthetic operator probes. Nothing here sets simulator latencies."""
from hashlib import sha256
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from .environment_b import dump, table


SEED = 20261212
ATOL, RTOL = 5e-5, 2e-5


def _operators():
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    opts = dict(dtype=torch.float32, device="cpu")

    def sample(*shape):
        return torch.rand(*shape, generator=rng, **opts)*2-1

    def mel(seconds, hz, bands):
        # Right pad the last windows, one 25 ms frame per 10 ms stride.
        width, stride = hz//40, hz//100
        nfft = 1 << (width-1).bit_length()
        audio = sample(seconds*hz)
        window = torch.hann_window(width, **opts)
        edges = 700*((1+hz/1400)**torch.linspace(0, 1, bands+2, **opts)-1)
        freq = torch.linspace(0, hz/2, nfft//2+1, **opts)[:, None]
        up = (freq-edges[:-2])/(edges[1:-1]-edges[:-2])
        down = (edges[2:]-freq)/(edges[2:]-edges[1:-1])
        bank = torch.minimum(up, down).clamp_min(0)

        def compute():
            frames = F.pad(audio, (0, width-stride)).unfold(0, width, stride)
            power = torch.fft.rfft(frames*window, n=nfft, norm="ortho").abs().square()
            return (power @ bank).clamp_min(1e-8).log()
        return compute, (audio, window, bank)

    signals = sample(8, 3, 8192)
    query, index = F.normalize(sample(6, 512)), F.normalize(sample(16384, 512))
    images = sample(12, 3, 192, 192)
    axis = torch.linspace(-.7, .7, 112, **opts)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1) + .25*sample(12, 1, 1, 2)
    return dict(acoustic=mel(4, 24000, 64), speech=mel(6, 16000, 80),
                vibration=(lambda: torch.fft.rfft(signals, norm="ortho").abs().square(), (signals,)),
                search=(lambda: query @ index.T, (query, index)),
                crop=(lambda: F.grid_sample(images, grid, mode="bilinear", align_corners=False),
                      (images, grid)))


def _time(fn, repeats):
    for _ in range(3):
        fn()
    ns, outputs = [], []
    for _ in range(repeats):
        start = perf_counter_ns()
        y = fn()
        elapsed = perf_counter_ns()-start
        if elapsed <= 0 or y.dtype != torch.float32 or y.device.type != "cpu":
            raise ValueError("Invalid CPU timing or tensor")
        ns.append(elapsed)
        outputs.append(y.numpy())
    return ns, outputs


@torch.inference_mode()
def _measure(out, blocks, repeats):
    previous = torch.get_num_threads()
    raw, pairs, evidence = [], [], {}
    try:
        torch.set_num_threads(1)
        ops = _operators()
        for name, (fn, inputs) in ops.items():
            fingerprints = [sha256(v.numpy().tobytes()).hexdigest() for v in inputs]
            ratios = []
            for b in range(blocks):
                order = (1, 4) if b % 2 == 0 else (4, 1)
                timed = {}
                for n in order:
                    torch.set_num_threads(n)
                    if torch.get_num_threads() != n:
                        raise ValueError("Thread setting ignored")
                    timed[n] = _time(fn, repeats)
                one, four = timed[1][0], timed[4][0]
                ratios.append(median(one)/median(four))
                key = dict(operator=name, block=b+1, first_threads=order[0])
                for i, (a, z) in enumerate(zip(timed[1][1], timed[4][1], strict=True)):
                    if a.shape != z.shape:
                        raise ValueError("Mismatched tensor shape")
                    error = abs(a-z)
                    scaled = float((error/(ATOL+RTOL*abs(a))).max())
                    if not scaled <= 1:
                        raise ValueError(f"Output mismatch: {name}, block {b+1}, sample {i+1}")
                    raw.append(dict(**key, repeat=i+1, ns1=one[i], ns4=four[i], elements=a.size,
                                    max_abs=float(error.max()), max_scaled=scaled))
                pairs.append(dict(**key, median1_ms=median(one)/1e6, median4_ms=median(four)/1e6,
                                  speedup=ratios[-1]))
            evidence[name] = dict(input_sha256=fingerprints, output_shape=list(a.shape),
                                  median_speedup=median(ratios), minimum=min(ratios), maximum=max(ratios),
                                  faster_blocks=sum(x > 1 for x in ratios),
                                  max_abs=max(r["max_abs"] for r in raw if r["operator"] == name))
    finally:
        torch.set_num_threads(previous)
    result = dict(seed=SEED, system=platform.system(), processor=platform.processor(),
                  torch=str(torch.__version__), blocks=blocks, warmup=3, repeats=repeats,
                  atol=ATOL, rtol=RTOL, original_threads=previous, final_threads=torch.get_num_threads(),
                  operators=evidence, timings=len(raw)*2, physical_gs=0)
    table(out/"cpu_samples.csv", raw)
    table(out/"cpu_blocks.csv", pairs)
    dump(out/"cpu_summary.json", result)
    return result


def run(out):
    return _measure(out, 10, 20)
