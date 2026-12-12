"""Serialize deterministic synthetic batches independently of the city profile builder."""
import csv
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import struct
import zlib

import numpy as np

from ..paths import CONFIG


SOURCE = CONFIG / "city_workloads.json"
HEADER = struct.Struct("<4sBBHQ16s")
SEED = 20261212


def _rgb(service, count, height, width, capacity, notes):
    """Compare two lossless encodings with the proposed per-frame slot."""
    rng = np.random.default_rng([SEED, {"traffic": 0, "activity": 2, "gesture": 8}[service]])
    y, x, c = np.ogrid[:height, :width, :3]
    base = (x//16 + 2*(y//16) + 32*c).astype("u1")
    frames = np.stack([base+i for i in range(count)])
    slots = np.zeros((count, capacity), "u1")
    smooth, noise = [], []
    for i, frame in enumerate(frames):
        encoded = zlib.compress(frame.tobytes(), level=6)
        smooth.append(len(encoded))
        noise.append(len(zlib.compress(rng.bytes(frame.nbytes), level=6)))
        if len(encoded) > capacity:
            raise ValueError("Synthetic round-trip input exceeds its configured test slot")
        slots[i, :len(encoded)] = np.frombuffer(encoded, "u1")
        decoded = zlib.decompress(slots[i].tobytes())
        if decoded != frame.tobytes():
            raise ValueError("Lossless frame round trip failed")
        frames[i] = np.frombuffer(decoded, "u1").reshape(frame.shape)
    notes["compression"][service] = dict(codec="zlib level 6", frame_shape=frames.shape[1:],
        slot_B=capacity, smooth_B=smooth, noise_B=noise, noise_overflow=sum(n > capacity for n in noise))
    return slots, frames


def _audio(service, seconds, hz, bands, notes):
    """A specified framing convention for a synthetic 16-bit mono test tone."""
    t = np.arange(seconds*hz)/hz
    pcm = (12000*np.sin(2*np.pi*440*t)).astype("<i2")
    hop, size = hz//100, hz//40
    pad = size-hop
    windows = np.lib.stride_tricks.sliding_window_view
    valid = windows(pcm, size)[::hop]
    padded = windows(np.pad(pcm, (0, pad)), size)[::hop]
    nfft = 1 << (size-1).bit_length()
    power = abs(np.fft.rfft(padded*np.hanning(size), n=nfft))**2
    freq = np.fft.rfftfreq(nfft, 1/hz)[:, None]
    knots = 700*np.expm1(np.linspace(0, np.log1p(hz/1400), bands+2))
    left = (freq-knots[:-2])/(knots[1:-1]-knots[:-2])
    right = (knots[2:]-freq)/(knots[2:]-knots[1:-1])
    bank = np.maximum(0, np.minimum(left, right))
    features = np.log1p(power @ bank).astype("<f4")
    notes["audio"][service] = dict(hz=hz, hop=hop, frame=size, nfft=nfft, pad_right=pad,
        raw_frames=len(valid), padded_frames=len(padded), unpadded_B=features[:len(valid)].nbytes+HEADER.size)
    return pcm, features


def _batches(notes):
    """Raw inputs, actual transforms and explicitly empty inference slots."""
    def slot(shape, dtype):
        return "empty_slot", np.zeros(shape, dtype)

    def raw(service, shape, dtype):
        rng = np.random.default_rng([SEED, service])
        a = rng.integers(0, 256, size=shape, dtype="u1") if dtype == "u1" else rng.standard_normal(shape).astype(dtype)
        return "synthetic_input", a

    slots, frames = _rgb("traffic", 4, 480, 640, 65536, notes)
    resized = frames[:, np.arange(320)*480//320, :, :][:, :, ::2]
    yield "traffic", [("encoded_slot", slots), ("nearest_resize", resized),
                      slot((4, 32, 6), "<f4"), slot(16, "V12")]
    yield "visual_search", [raw(1, (6, 192, 192, 3), "u1"), slot((6, 512), "<f2"),
                            slot((6, 20), "V16"), slot((6, 5), "V16")]
    slots, frames = _rgb("activity", 8, 240, 320, 24576, notes)
    patches = np.stack([frames[:, 40:200, x:x+96] for x in (32, 192)], axis=1)
    yield "activity", [("encoded_slot", slots), ("fixed_crops", patches),
                       slot((8, 2, 17, 3), "<f4"), slot((2, 12), "<f4")]
    pcm, mel = _audio("acoustic", 4, 24000, 64, notes)
    yield "acoustic", [("synthetic_input", pcm), ("log_mel", mel), slot((4, 256), "<f2"), slot(4, "V12")]
    samples = np.random.default_rng([SEED, 4]).integers(-32768, 32768, (8, 3, 8192), dtype="<i2")
    power = (abs(np.fft.rfft(samples))**2).astype("<f4")
    bands = np.stack([part.mean(axis=-1) for part in np.array_split(power, 32, axis=-1)], axis=-1)
    yield "machinery", [("synthetic_input", samples), ("power", power), ("band_means", bands), slot(8, "V16")]
    pcm, mel = _audio("speech", 6, 16000, 80, notes)
    yield "speech", [("synthetic_input", pcm), ("log_mel", mel), slot(96, "V12"), slot(1, "V384")]
    points = raw(6, (49152, 4), "<f4")
    cloud = points[1]
    spatial = cloud[cloud[:, 0] >= 0]
    notes["point_cloud"] = dict(even_rows=len(cloud[::2]), positive_x_rows=len(spatial),
                                positive_x_B=spatial.nbytes+HEADER.size)
    yield "point_cloud", [points, ("even_rows", cloud[::2]), slot((96, 10), "<f4"), slot(96, "V16")]
    samples = raw(7, (120, 8), "<f4")
    yield "air_quality", [samples, ("six_columns", samples[1][:, :6]), slot((6, 12), "<f4"), slot(6, "V12")]
    slots, frames = _rgb("gesture", 12, 224, 224, 12288, notes)
    yield "gesture", [("encoded_slot", slots), ("fixed_crop", frames[:, 56:168, 56:168]), slot(12, "V16")]
    yield "ocr", [raw(9, (6, 256, 256), "u1"), slot((6, 48), "<u2"), slot((6, 48), "<u2")]


def measure(raw):
    notes = dict(compression={}, audio={})
    rows = []
    for i, ((name, batch), item) in enumerate(zip(_batches(notes), raw["services"], strict=True)):
        if item["name"] != name or len(item["stages"])+1 != len(batch):
            raise ValueError("Unexpected service identity or stage count")
        for j, ((method, tensor), shape) in enumerate(zip(batch, item["payloads"], strict=True)):
            data = tensor.tobytes(order="C")
            packet = HEADER.pack(b"CITY", i, j, 1, len(data), sha256(data).digest()[:16]) + data
            recovered = np.frombuffer(packet, tensor.dtype, offset=HEADER.size).reshape(tensor.shape)
            if not np.array_equal(recovered, tensor):
                raise ValueError("Payload round trip failed")
            expected = raw["envelope_bytes"] + prod(shape)
            role = "input" if j == 0 else ("output" if j == len(batch)-1 else "intermediate")
            rows.append(dict(service=i, name=name, boundary=j, role=role, method=method,
                             shape="x".join(map(str, tensor.shape)), dtype=tensor.dtype.str,
                             data_B=len(data), serialized_B=len(packet), configured_B=expected,
                             delta_B=len(packet)-expected, serialized_Mbit=len(packet)*8/1e6,
                             sha256=sha256(packet).hexdigest()))
    return rows, notes


def run(out: Path):
    """Write only small byte evidence to an existing result directory."""
    src = SOURCE.read_bytes()
    rows, notes = measure(json.loads(src))
    report = dict(scope="Synthetic tensors and empty fixed slots only. No learned inference, "
                  "real-world traces, hardware timings, network simulation or parameter changes.",
                  seed=SEED, numpy=np.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION,
                  workload_sha256=sha256(src).hexdigest(), header_B=HEADER.size, boundaries=len(rows),
                  intermediate=sum(r["role"] == "intermediate" for r in rows),
                  empty_slots=sum(r["method"] == "empty_slot" for r in rows),
                  mismatches=sum(r["delta_B"] != 0 for r in rows), **notes)
    if (out/"payload.json").exists():
        raise FileExistsError(out/"payload.json")
    with (out/"payload.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out/"payload.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report
