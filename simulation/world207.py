"""Fresh systems. Rows are records in a transaction, not separate arrivals."""
import numpy as np
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from simulation.world203 import _network, _ou, _stream


# Operator names identify private assets. An index is counted only where read.
# tuple = (semantics, primitive, number of private feature tables, input B/row).
CHAINS = {
    "passage": (("word_vectors", "context", 1, 8), ("postings", "retrieve", 1, 0),
                ("late_interaction", "rank", 1, 0)),
    "recommend": (("profile", "lookup", 1, 16), ("candidate_join", "cross", 1, 0),
                  ("preference", "rank", 1, 0)),
    "neighbourhood": (("adjacency", "expand", 1, 8), ("vertex_features", "reduce", 1, 0),
                      ("classification", "mlp", 0, 0)),
    "routing": (("road_segments", "range", 1, 24), ("next_hop", "expand", 1, 0),
                ("path_cost", "reduce", 1, 0)),
    "spectrum": (("window_spectrum", "fft", 0, 128), ("fingerprint", "retrieve", 1, 0),
                 ("phase_align", "align", 1, 0)),
    "forecast": (("history", "lookup", 1, 32), ("temporal_attention", "context", 0, 0),
                 ("seasonal_regression", "mlp", 0, 0)),
    "correspondence": (("patches", "mlp", 0, 96), ("keypoints", "retrieve", 1, 0),
                       ("geometry", "align", 1, 0)),
    "entity": (("aliases", "range", 1, 32), ("attributes", "cross", 1, 0),
               ("relation_evidence", "context", 1, 0), ("resolution", "rank", 0, 0)),
    "fraud": (("account_history", "lookup", 1, 32), ("counterparties", "expand", 1, 0),
              ("neighbour_risk", "reduce", 1, 0), ("decision", "mlp", 0, 0)),
    "translation": (("source_lexicon", "context", 1, 8), ("phrase_memory", "retrieve", 1, 0),
                    ("target_tokens", "context", 1, 0)),
    "deduplication": (("block_signature", "lookup", 1, 16),
                      ("duplicate_pairs", "cross", 1, 0), ("clusters", "reduce", 0, 0)),
    "point_cloud": (("voxel", "range", 1, 24), ("spatial_neighbours", "expand", 1, 0),
                    ("pool", "reduce", 0, 0), ("surface", "mlp", 0, 0)),
}
MIB, GIB = 2**20, 2**30
# Number of distinct record fields emitted by each stage. Non-index stages
# operate on their predecessor's fields and emit one pooled representation.
VIEWS = {
    "passage": (2, 8, 4),            # term context, passage spans, query facets
    "recommend": (4, 4, 4),         # history windows, item fields, preferences
    "neighbourhood": (2, 4, 1),     # directed edges and vertex attributes
    "routing": (2, 2, 4),           # orientations, turn types, cost components
    "spectrum": (1, 4, 2),          # subbands and phase pair
    "forecast": (8, 1, 1),          # history windows
    "correspondence": (1, 4, 2),    # image scales and coordinate pair
    "entity": (4, 4, 2, 1),         # aliases, attributes, relation direction
    "fraud": (4, 2, 4, 1),
    "translation": (2, 4, 2),
    "deduplication": (4, 4, 1),
    "point_cloud": (4, 2, 1, 1),
}


def catalog(seed):
    rng = _stream(seed, 701)
    names = list(CHAINS)
    selected = names[:8] + [s for s in names[8:] if rng.random() < .5]
    stages, offsets = [], [0]
    for b, name in enumerate(selected):
        d = int(rng.choice([512, 768, 1024]))
        rows = int(rng.integers(2048, 4097))
        records = int(rng.integers(4_000_000, 9_000_001))
        chain = CHAINS[name]
        incoming = rows * chain[0][3]
        expansion = 1
        for i, (field, op, indexed, _) in enumerate(chain):
            fan = int(rng.integers(2, 5))
            out, touched = rows, rows
            weights, ops = 0, 0
            if op == 'context':
                # Local attention and a 4d-wide FFN. No quadratic global mask.
                weights = 12*d*d
                ops = 2*rows*weights + 4*rows*d*min(rows, 128)
            elif op == 'mlp':
                weights = 8*d*d
                ops = 2*rows*weights
            elif op == 'fft':
                ops = 5*rows*d*np.log2(d)
            elif op == 'range':
                touched = rows*fan
                out = round(rows*rng.uniform(.5, 1.))
                ops = 2*touched*d
            elif op == 'expand':
                expansion = fan
                out = touched = rows*fan
                ops = out*d
            elif op == 'reduce':
                out = round(rows / (expansion if expansion > 1 else fan))
                weights = d*d
                ops = (rows + 2*out*d)*d
            elif op == 'retrieve':
                # Per query record scan a posting list and keep its best matches.
                touched = rows*fan*8
                out = rows*fan
                expansion = fan
                ops = 3*touched*d
            elif op == 'align':
                out = round(rows/expansion)
                weights = 2*d*d
                ops = 2*rows*weights + 3*rows*d
            elif op == 'lookup':
                touched = rows*fan
                ops = touched*d
            elif op == 'rank':
                weights = 4*d*d
                ops = 2*rows*weights
            elif op == 'cross':
                weights = 3*d*d
                ops = 2*rows*weights + rows*d
            else:
                raise ValueError(op)
            touched *= indexed
            # One disjoint field table per named indexed operator. Permanent
            # assets and the resident serving partition have different units.
            entries = indexed * records
            table = entries*(4*d + 8)
            hot = int(entries*rng.uniform(.125, .375))*(4*d + 8)
            params = 4*weights
            output = 0 if i == len(chain)-1 else 4*out*d
            # One reusable activation arena, independent of concurrent jobs.
            workspace = 4*max(rows, out)*d*(4 if op in ('mlp', 'context') else 1)
            moved = incoming + output + params + touched*(4*d+8)
            stages.append((b, field, op, rows, d, out, entries, hot, table, params, touched,
                           ops/1e9, moved/1e9, incoming/MIB, output/MIB,
                           (hot+params+workspace)/GIB, (table+params)/GIB))
            rows, incoming = out, output
        offsets.append(len(stages))
    keys = 'biz field op rows width out_rows entries hot table weights touched ops gb before data r s'.split()
    w = {k: np.array(v) for k, v in zip(keys, zip(*stages))}
    # Analytic transforms without weights still need persisted transform plans.
    if np.any(w['s'] == 0):
        fft = w['op'] == 'fft'
        w['s'][fft] = 8*w['width'][fft]/GIB
    w['offset'] = np.array(offsets, np.int32)
    w['names'] = np.array(selected)
    w['inputs'] = w['before'][w['offset'][:-1]].copy()
    return w


def multivector(w):
    """Derive table storage, traffic, working set and work from the same fields."""
    v = np.concatenate([VIEWS[name] for name in w['names']])
    d, n, out = w['width'], w['rows'], w['out_rows']
    first, last = w['offset'][:-1], w['offset'][1:]-1
    previous = np.roll(v, 1)
    previous[first] = 1
    codes = d//8 + 8
    hot = w['entries'] * v * codes
    table = hot + w['entries'] * v * (2*d)
    data = (out*v*d*4/MIB).astype(float)
    data[last] = 0.
    before = np.roll(data, 1)
    before[first] = w['inputs']
    # The selected FP16 rows are expanded to FP32 once. Scan cost includes the
    # coarse dot product, not the distinct full-precision refinement.
    read = np.where(w['entries']>0, out, 0)*v*4*d
    scan = w['touched'] * v * codes
    lookup_time = read*1.1235e-10 + scan*1.6007e-10
    # Each field group is pooled at the next operator, except the final group.
    final = np.zeros_like(v, dtype=bool)
    final[last] = True
    receive = np.where(previous>1, previous, 0)
    finish = np.where(final & (v>1), v, 0)
    qkv = (n*receive + out*finish)*6*d*d
    interactions = (n*receive**2 + out*finish**2)*4*d
    fast_scan = w['op']=='retrieve'
    native = np.where(fast_scan, 0., w['ops'])
    flops = native + (qkv + interactions)/1e9
    seconds = native/722.67 + (qkv+interactions)/809.53e9 + lookup_time
    weights = w['weights'] + 12*d*d*((receive>0).astype(int)+(finish>0))
    arena = np.maximum.reduce([4*n*d*4, 4*previous*n*d*3, 4*v*out*d,
                               4*finish*out*d*3])
    disk = table + weights + np.where(w['op']=='fft', 8*d, 0)
    w.update(views=v, previous_views=previous, hot=hot, table=table, weights=weights,
             data=data, before=before, ops=flops, gb=(read+scan)/1e9,
             r=(hot+weights+arena)/GIB, s=disk/GIB, reference_seconds=seconds)
    return w


def generate(seed, days=1):
    if not isinstance(days, int) or days < 1:
        raise ValueError(days)
    w = multivector(catalog(seed))
    rng = _stream(seed, 702)
    n = int(rng.integers(32, 41))
    g = int(rng.integers(5, 10))
    centres = rng.uniform(0, 40, (g, 2))
    region = np.r_[np.arange(g), rng.integers(g, size=n-g)]
    xy = centres[region] + rng.normal(0, 2, (n, 2))
    shared = rng.standard_normal(n)
    def attribute():
        return ndtr(.7*shared + np.sqrt(.51)*rng.standard_normal(n))
    physical = 8. * 2**np.floor(4*attribute())
    volume = 128. * 2**np.floor(4*attribute())
    ram = physical*rng.uniform(.68, .90, n)
    ssd = volume*(1e9/GIB)*rng.uniform(.65, .9, n)
    q = attribute()
    nic = np.array([1., 2.5, 5., 10.])[np.floor(q*4).astype(int)]
    fabric = _network(seed, q, xy, nic)
    # One effective per-node speed for both constituents. Never assign an
    # application-specific multiplier or force a node ranking reversal.
    speed = 2.5**(attribute()-.5)
    work = w['reference_seconds'][:, None] / speed
    frames = days*288
    def field(key, count, tau, dt, width):
        return _ou(_stream(seed, key), count, tau, dt, width)
    regional = field(703, frames, 90., 5., g)
    cpu = .60 + .35*ndtr(.6*regional[:, region] + .8*field(704, frames, 60., 5., n))
    link_groups = region[np.r_[np.arange(n), np.arange(n), fabric['edge'][:, 0]]]
    avail = .6*regional[:, link_groups] + .8*field(705, frames, 45., 5., len(link_groups))
    bw = (.60 + .35*ndtr(avail))*fabric['nominal_bw']
    b = len(w['names'])
    users = rng.integers(300, 701, n)
    affinity = rng.normal(0, .45, b) - cdist(xy, rng.uniform(0, 40, (b, 2)))/30
    # Independent subscription per service. Adding a service can add demand.
    prob = 1/(1+np.exp(1-affinity))
    subs = rng.binomial(users[:, None], prob)
    active = rng.uniform(.06, .14, b)
    periods = rng.uniform(35, 95, b)
    base = subs*active/periods
    ticks = frames//3
    local = field(706, ticks, 4., .25, g*b).reshape(ticks, g, b)[:, region]
    regional_interest = field(707, ticks, 8., .25, g)[:, region, None]
    business = field(708, ticks, 12., .25, b)[:, None]
    activity = .30*local + .2*regional_interest + .25*business
    phase = rng.uniform(0, 2*np.pi, (g, b))[region]
    cycle = 1 + .20*np.cos(np.arange(ticks)[:, None, None]*np.pi/48 + phase)
    demand = base*cycle*np.exp(activity-.5*(.30**2+.20**2+.25**2))
    content = field(709, ticks, 6., .25, n*b).reshape(ticks, n, b)
    scale = .70+.60*ndtr(.28*local + .96*content)
    return dict(**w, **fabric, physical_ram=physical, disk_gb=volume, ram=ram, ssd=ssd,
                speed=speed, cpu=np.ascontiguousarray(cpu), bw=np.ascontiguousarray(bw),
                work=work, xy=xy, region=region, nic=nic, users=users, subs=subs, active=active,
                periods=periods, base=base, demand=np.ascontiguousarray(demand), scale=scale)
