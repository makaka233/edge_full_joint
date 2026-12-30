"""Resident CPU operator probes. Run from project root: python -B simulation/profile197.py

Synthetic transactions exercise work and data layouts only. Random dense weights
have no task accuracy. The samples do not calibrate any remote target machine.
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"

import argparse
import gc
import hashlib
import io
import json
import lzma
import platform
from pathlib import Path
from statistics import median
import struct
import time
import zlib

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import scipy
from scipy import ndimage as ndi, sparse
import torch
from torch import nn


DEST = Path("runs/results/REBUILD197/profiles")
SEED = 1970411
MIB = 2**20
RNG = np.random.default_rng(SEED)
stages, inputs = [], []
core_pair = None
repeat = False
domain = False


def octets(x):
    if isinstance(x, (tuple, list)):
        return sum(map(octets, x))
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    return len(x) if isinstance(x, bytes) else x.nbytes


def start(service, payload, layout):
    global current
    current = service
    inputs.append({"service": service, "bytes": octets(payload), "layout": layout})


def timed(f, count):
    c = time.process_time_ns()
    w = time.perf_counter_ns()
    for _ in range(count):
        f()
    return {"n": count, "wall": (time.perf_counter_ns()-w)*1e-9,
            "cpu": (time.process_time_ns()-c)*1e-9}


def probe(name, f, working_mib, operation, output, resident=0):
    if isinstance(resident, nn.Module):
        resident = sum(octets(x) for x in resident.state_dict().values())
    row = dict(name=name, service=current, operation=operation, output=output,
               working_mib=working_mib, resident_mib=resident/MIB, resident_bytes=resident)
    settings = (1, 4)
    if core_pair:
        settings = ('P', 'E') if len(stages)%2 == 0 else ('E', 'P')
    if repeat:
        settings = (4,) if len(stages) in (11,12,14,18) else ()
    if repeat or core_pair:
        result = f()
        row["out_bytes"] = octets(result)
    for threads in settings:
        if core_pair:
            core_pair.pin(threads)
        torch.set_num_threads(1 if core_pair else threads)
        result = f()
        if threads == 1:
            row["out_bytes"] = octets(result)
        assert row["out_bytes"] == octets(result)
        first = timed(f, 1)
        n = max(1, round((1.2 if repeat else .33) / max(.00001, first["wall"])))
        trials = []
        for _ in range(5 if repeat else 3):
            sample = timed(f, n)
            while sample["cpu"] < .25 and sample["wall"] < 3:
                n *= 2
                sample = timed(f, n)
            trials.append(sample)
            if core_pair:
                core_pair.check(threads)
        row[f"samples{threads}"] = trials
        for k in ("wall", "cpu"):
            row[k+str(threads)] = median(s[k]/s["n"] for s in trials)
    torch.set_num_threads(1)
    stages.append(row)
    if core_pair:
        row['ratio_cpu_E_P'] = row['cpuE']/row['cpuP']
        row['ratio_wall_E_P'] = row['wallE']/row['wallP']
    timings = ' '.join(f"{key} {row['wall'+str(key)]:.6f} {row['cpu'+str(key)]:.6f}"
                       for key in settings)
    print(f"{len(stages):2d} {name:22} {timings} {row['out_bytes']}", flush=True)
    return result


def encode(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def media():
    y, x = np.indices((1080, 1920), dtype=np.float32)
    luma = 127 + 60*np.sin(x/45) + 45*np.cos(y/88) + RNG.normal(0, 8, x.shape)
    frame = np.stack([luma, luma+18*np.sin(x/80), luma+27*np.cos(y/60)], -1)
    data = encode(Image.fromarray(frame.clip(0, 255).astype('uint8')), 'JPEG', quality=88)
    start('media', data, '1920x1080 JPEG Q88, synthetic multiscale luma with sensor noise')
    raw = probe('decode_rgb', lambda: Image.open(io.BytesIO(data)).convert('RGB').tobytes(),
                26, 'JPEG decode and RGB packing', '1080x1920x3 uint8 RGB')

    def transform():
        im = Image.frombytes('RGB', (1920,1080), raw)
        im = im.resize((1280,720), Image.Resampling.LANCZOS)
        return im.filter(ImageFilter.UnsharpMask(1.2, 120, 3)).tobytes()

    rgb = probe('resize_sharpen', transform, 32, 'Lanczos resize and unsharp mask',
                '720x1280x3 uint8 RGB')
    probe('webp_delivery', lambda: encode(Image.frombytes('RGB',(1280,720),rgb),
          'WEBP', quality=80, method=4), 26, 'WebP Q80 encode', 'WebP bitstream')


def document():
    page = Image.new('L', (1700,2200), 247)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=28)
    for i in range(44):
        draw.text((75,45+i*48), f"INVOICE {i:04}  " + "  ".join(
            f"{a:06}" for a in RNG.integers(0,1000000,10)), font=font, fill=22)
    data = encode(page, 'PNG')
    start('document', data, '200 dpi US Letter, 44 synthetic invoice rows, 8-bit gray PNG')

    def threshold():
        p = np.array(Image.open(io.BytesIO(data)), dtype=np.float32)
        return (p < ndi.uniform_filter(p, 35)-15).astype(np.uint8)

    mask = probe('page_threshold', threshold, 52, 'PNG decode and adaptive box threshold',
                 '2200x1700 uint8 binary page')

    def segment():
        regions = ndi.find_objects(ndi.label(mask.sum(1)>5)[0])
        return np.stack([np.asarray(Image.fromarray(mask[s[0]]).resize((384,32)))
                         for s in regions])

    lines = probe('line_extraction', segment, 7, 'Row projection, connected runs and line resizing',
                  'N lines x 32 x 384 uint8')
    conv = nn.Sequential(nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(64,128,3,padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d((1,96)), nn.Conv2d(128,96,1)).eval()

    def recognise():
        scores = torch.cat([conv(batch).squeeze(2).transpose(1,2) for batch in
                            torch.from_numpy(lines).float().unsqueeze(1).split(8)])
        return scores.softmax(-1).to(torch.float16)

    probe('line_logits', recognise, 50, 'Three convolutional blocks, batch 8, character probabilities',
          f'{len(lines)} lines x 96 positions x 96 classes fp16', conv)


def transformer(dim, layers):
    return nn.Sequential(*(nn.TransformerEncoderLayer(dim, dim//64, dim*4, dropout=0,
                         batch_first=True) for _ in range(layers))).eval()


def retrieval():
    tokens = torch.randint(8192,(1,128),dtype=torch.int32)
    start('retrieval', tokens, '128 int32 client token IDs')
    encoder = nn.Sequential(nn.Embedding(8192,384), transformer(384,4)).eval()
    q = probe('encode_query', lambda: encoder(tokens).mean(1).squeeze(0), 10,
              '384-wide four-layer transformer mean pooling', '384 fp32', encoder)
    rows = 1048576 if domain else 65536
    k = 100 if domain else 32
    table = torch.randn(rows,384)
    docs = torch.randint(8192,(rows,96),dtype=torch.int32)

    def shortlist():
        scores, ids = torch.mv(table,q).topk(k)
        return tokens, ids.int(), scores, docs[ids]

    text, ids, scores, snippets = probe('dense_search', shortlist, 32 if domain else 3,
        f'Exhaustive inner products for {rows} documents and top-{k} snippet fetch',
        f'query, {k} int32 IDs, {k} fp32 scores and {k}x96 int32 tokens', octets((table,docs)))
    cross = nn.Sequential(nn.Embedding(8192,128), transformer(128,2), nn.Linear(128,1)).eval()

    def rerank():
        pairs = torch.cat([text.expand(k,-1), snippets],1)
        logits = torch.cat([cross(b).mean((1,2)) for b in pairs.split(8)])
        values, order = (scores+logits).topk(10)
        return ids[order], values

    probe('cross_rerank', rerank, 38, f'Two-layer cross encoder over {k}x224 tokens, batch 8',
          '10 int32 IDs and fp32 scores', cross)


def graph():
    n = 1048576 if domain else 131072
    seeds = RNG.choice(n,1024 if domain else 64,replace=False).astype('int32')
    start('graph', seeds, f'{len(seeds)} int32 entity IDs')
    adj = RNG.integers(0,n,(n,16),dtype=np.int32)

    def expand():
        one = adj[seeds].ravel()
        nodes = np.unique(np.concatenate((seeds, one, adj[one].ravel())))
        remap = np.full(n,-1,dtype=np.int32)
        remap[nodes] = np.arange(len(nodes))
        edges = remap[adj[nodes]]
        rows, cols = np.nonzero(edges >= 0)
        return nodes, remap[seeds], rows.astype('int32'), edges[rows,cols]

    nodes, src, a, b = probe('subgraph', expand, 128 if domain else 9, 'Two-hop expansion and induced edges',
        'int32 global IDs, local seeds, and COO row/col indices', octets(adj))

    def diffuse():
        m = len(nodes)
        p = np.bincount(src,minlength=m)/len(src)
        count = np.bincount(a,minlength=m)
        mat = sparse.csr_matrix((1./count[a],(b,a)),shape=(m,m))
        v = p
        for _ in range(12):
            v = .85*(mat@v) + (.15 + .85*v[count==0].sum())*p
        return nodes, src, v.astype('float32')

    nodes, src, score = probe('graph_diffusion', diffuse, 96 if domain else 6,
        'CSR construction and 12 personalized random walk rounds including dangling nodes',
        'node IDs, seed indices and fp32 diffusion scores')
    features = torch.randn(n,128)

    def correlate():
        f = features[torch.from_numpy(nodes).long()]
        selected = f[torch.from_numpy(src).long()]
        sims = f @ selected.mean(0) if domain else (f @ selected.T).mean(1)
        values, order = (sims * torch.from_numpy(score)).topk(64)
        return nodes[order.numpy()], values

    probe('attribute_join', correlate, 144 if domain else 21, '128-wide entity join and seed similarity weighted by graph rank',
          '64 int32 IDs and fp32 scores', octets(features))


def audio():
    t = np.arange(160000)/16000
    pcm = ((np.sin(2*np.pi*t*(220+30*t)) * np.sin(2*np.pi*t*2) +
            RNG.normal(0,.015,t.shape))*20000).astype('<i2')
    data = zlib.compress(pcm.tobytes())
    start('audio', data, '10 s 16 kHz mono synthetic chirp and noise, zlib signed PCM16')
    window = torch.hann_window(400)
    freq = torch.linspace(0,8000,257)
    hz = 700*(10**torch.linspace(0,np.log10(1+8000/700),82)-1)
    bank = torch.minimum((freq-hz[:-2,None])/(hz[1:-1,None]-hz[:-2,None]),
                  (hz[2:,None]-freq)/(hz[2:,None]-hz[1:-1,None])).clamp_min(0)

    def spectra():
        x = torch.from_numpy(np.frombuffer(zlib.decompress(data),'<i2').astype('float32'))
        f = torch.stft(x/32768,512,160,400,window,return_complex=True)
        return (bank@f.abs().square()+1e-8).log()

    mel = probe('mel_features', spectra, 9, 'Inflate, STFT 25ms Hann, 10ms hop, 80 log-mel bands',
                '80 x 1001 fp32', octets((window, bank)))
    model = nn.Sequential(nn.Conv1d(80,256,5,4,2), nn.GELU()).eval()
    trans = transformer(256,4)
    hidden = probe('acoustic_encoder', lambda: trans(model(mel[None]).transpose(1,2)), 12,
        'Stride-4 convolution and 4 transformer layers', '251x256 fp32',
        sum(octets(p) for m in (model,trans) for p in m.parameters()))
    rnn = nn.LSTM(256,128,2,batch_first=True,bidirectional=True).eval()
    head = nn.Linear(256,128).eval()
    probe('phoneme_scores', lambda: head(rnn(hidden)[0]).softmax(-1).half(), 9,
          'Two bidirectional LSTM layers and output projection', '251x128 fp16',
          sum(octets(p) for m in (rnn,head) for p in m.parameters()))


def raster():
    tile = (ndi.gaussian_filter(RNG.normal(size=(1024,1024)), 8)*8500).astype('<i2')
    packed = zlib.compress(tile.tobytes())
    request = struct.pack('<iff',17,.1,2.)
    start('raster', request, 'int32 local terrain tile ID, fp32 vertical scale and cell size')

    def dem():
        _, scale, _ = struct.unpack('<iff',request)
        heights = np.frombuffer(zlib.decompress(packed),'<i2').reshape(1024,1024)
        return ndi.gaussian_filter(heights.astype('float32')*scale, 1.5)

    height = probe('terrain_tile', dem, 14, 'Resident terrain tile inflate, scale and Gaussian smooth',
                   '1024x1024 fp32 elevation', len(packed))

    def gradient():
        y,x = np.gradient(height,2.)
        return (np.arctan(np.hypot(x,y))*160).astype('uint8'), (
            (np.arctan2(y,x)+np.pi)*40).astype('uint8')

    slope, aspect = probe('terrain_gradient', gradient, 28, 'Finite differences, slope and aspect',
                          'Two 1024x1024 uint8 bands')

    def regions():
        mask = (slope>88) & (aspect<126)
        labels, _ = ndi.label(ndi.binary_closing(mask))
        keep = np.bincount(labels.ravel()) > 32
        keep[0] = False
        return encode(Image.fromarray(keep[labels]), 'PNG')

    probe('region_mask', regions, 19, 'Slope and orientation screening, morphology and connected regions',
          'PNG binary mask')


def spectrum():
    t = np.arange(262144)
    carrier = np.exp(2j*np.pi*(.07*t+1e-7*t*t))
    raw = np.column_stack([carrier.real,carrier.imag])*10000 + RNG.normal(0,500,(len(t),2))
    data = zlib.compress(raw.astype('<i2').tobytes())
    start('spectrum', data, '262144 signed int16 I/Q pairs, synthetic noisy sweep, zlib')
    window = torch.hann_window(1024)

    def fft():
        iq = np.frombuffer(zlib.decompress(data),'<i2').reshape(-1,2).astype('float32')
        x = torch.view_as_complex(torch.from_numpy(iq)).unfold(0,1024,512)
        return (torch.fft.fft(x*window).abs().square()+1e-9).log().numpy()

    power = probe('channelizer', fft, 19, 'Inflate, overlapped complex FFT, log power',
                  '511x1024 fp32', octets(window))

    def events():
        noise = ndi.median_filter(power, size=(1,17))
        marked = ndi.maximum_filter(power-noise, size=(3,3)) > 4
        labels, _ = ndi.label(marked)
        return np.asarray([[s.start,s.stop,f.start,f.stop]
                           for s,f in ndi.find_objects(labels)],dtype=np.int32)

    probe('spectral_events', events, 15, 'Local median noise, peaks and connected region boxes',
          'N x 4 int32 event boxes')


def archive():
    log = RNG.integers(-64,65,(65536,12),dtype=np.int32).cumsum(0,dtype=np.int32)
    packet = zlib.compress(log.tobytes(),1)
    digest = hashlib.sha256(packet).digest()
    start('archive', packet+digest, '65536 records x 12 int32 counters, zlib level 1 and SHA256')

    def normalize():
        if hashlib.sha256(packet).digest() != digest:
            raise ValueError('damaged packet')
        values = np.frombuffer(zlib.decompress(packet),'<i4').reshape(-1,12)
        delta = np.empty_like(values)
        delta[0] = values[0]
        np.subtract(values[1:],values[:-1],out=delta[1:])
        return delta.T.copy().tobytes()

    delta = probe('verify_delta', normalize, 15, 'Check packet digest, inflate and delta-column transpose',
                  '12 x 65536 int32 deltas')

    def store():
        obj = lzma.compress(delta, preset=3)
        return hashlib.sha256(obj).digest()+struct.pack('<Q',len(obj))

    receipt = probe('xz_archive', store, 45, 'XZ preset 3 and object digest, no disk I/O',
                    '32 byte digest and uint64 archived size')
    stages[-1]['persist_bytes'] = int.from_bytes(receipt[32:], 'little')


if __name__ == '__main__':
    options = argparse.ArgumentParser()
    options.add_argument('--domain', action='store_true',help='Measure full million-item named collections')
    subset = options.add_mutually_exclusive_group()
    subset.add_argument('--corepair', action='store_true')
    subset.add_argument('--repeat', action='store_true', help='Recheck exploratory high-CV 4-thread stages')
    args = options.parse_args()
    domain = args.domain
    if domain:
        DEST = DEST/'domain'
    repeat = args.repeat
    if args.corepair:
        from corepair197 import CorePair
        core_pair = CorePair()
        print(core_pair.selected, flush=True)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        with torch.inference_mode():
            for service in (media, document, retrieval, graph, audio, raster, spectrum, archive):
                if domain:
                    RNG = np.random.default_rng(SEED+len(inputs))
                    torch.manual_seed(SEED+len(inputs))
                service()
                gc.collect()
    finally:
        if core_pair:
            core_pair.restore()
    assert len(stages)==22 and len(inputs)==8
    result = dict(stages=stages, inputs=[s['bytes'] for s in inputs], input_layouts=inputs,
        seed=SEED, elapsed_seconds=time.perf_counter()-started, host=platform.processor(),
        logical_cpus=os.cpu_count(), versions=dict(python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__, pillow=PIL.__version__),
        method=[
          'Synthetic operators, random untrained dense weights, CPU inference only. No semantic accuracy claim.',
          'Warm single transaction repeated n times. Median seconds per transaction across saved blocks.',
          'samples fields show whole-block seconds. Process CPU from process_time_ns, not wall times threads.',
          'Windows process accounting observed 15.625ms ticks. Blocks target at least 250ms process CPU.',
          '1/4 sets Torch intra-op limit (E/P = 1), inter-op and other library limits 1. Serial codecs stay serial.',
          'Packed payload bytes without transport framing. Setup, object transport and disk I/O excluded.',
          'working_mib is an engineering estimate of live buffers and workspace, not measured process RSS.',
          'resident_bytes counts explicit parameters, index or tile only, excluding library and framework state.',
          'No inference from this single host to hardware classes or target wall clock without calibration.'])
    name = 'local'
    if core_pair:
        name = 'corepair'
        result['cpu_sets'] = core_pair.meta
    if repeat:
        name = 'repeat'
        result['method'].append('Only 4-thread stages 11/12/14/18 remeasured after CV exceeded 10%.')
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/(name+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
