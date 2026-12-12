"""Offline candidate input audit. No native bindings, weights or policy callbacks."""
import argparse
from collections import deque
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from ..configuration import audit, digest
from ..paths import CONFIG, PROJECT, RESULTS
from .environment_b_demand import trace

SPEC = CONFIG / "environment_b_preview.json"


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def graph(spec):
    edges = [(8*g+i, 8*g+j) for g in range(4) for i, j in spec["local_edges"]]
    edges += [(8*g+i, 8*((g+1) % 4)+i) for i in spec["ring_gateways"] for g in range(4)]
    adj = [[] for _ in range(32)]
    if len(edges) != 52 or len({tuple(sorted(e)) for e in edges}) != 52:
        raise ValueError("Need 52 distinct links")
    for i, j in edges:
        if not 0 <= i < 32 or not 0 <= j < 32 or i == j:
            raise ValueError("Invalid physical endpoint")
        adj[i].append(j)
        adj[j].append(i)
    dist = np.full((32, 32), -1)
    for src in range(32):
        q = deque([src])
        dist[src, src] = 0
        while q:
            v = q.popleft()
            for u in adj[v]:
                if dist[src, u] < 0:
                    dist[src, u] = dist[src, v]+1
                    q.append(u)
    if dist.min() < 0:
        raise ValueError("Disconnected topology")
    return edges, dist


def scenario(spec, effective, key):
    base = effective["physical"]
    edges, hops = graph(spec)
    roles = spec["roles"] * 4
    raw = np.array([spec["role_specs"][r] for r in roles])
    rng = np.random.default_rng(key)
    amp = spec["jitter"]
    weights = raw * rng.uniform(1-amp, 1+amp, raw.shape)
    totals = raw.sum(0)
    totals[0] = sum(base["cpu"])
    cpu, ram, ssd, link = (weights * (totals / weights.sum(0))).T
    bw = np.array([spec["link_mbps_local_cross"][int(i//8 != j//8)] *
                   (link[i]+link[j])/2 for i,j in edges])
    bw *= sum(effective["compiled_tables"]["BANDWIDTH"])/(2*bw.sum())
    inputs = np.asarray(base["input"], float).copy()
    outputs = np.asarray(effective["compiled_tables"]["OUTPUT"], float).copy()
    for chain, data in zip(base["services"], spec["intermediate_input_Mbit"], strict=True):
        if len(data) != len(chain)-1:
            raise ValueError("Stage traffic shape mismatch")
        inputs[chain[1:]] = outputs[chain[:-1]] = data
    if min(inputs.min(), outputs.min(), cpu.min(), bw.min(), ram.min(), ssd.min()) <= 0:
        raise ValueError("Nonpositive input")
    return dict(key=key, regions=spec["regions"], roles=roles, cpu_CU_s=cpu.tolist(),
                ram_GiB=ram.tolist(), ssd_GiB=ssd.tolist(), edges=edges,
                link_Mbps_each_direction=bw.tolist(), ap_Mbps=spec["wireless_mbps"],
                services=base["services"], work_CU=base["work"], input_Mbit=inputs.tolist(),
                output_Mbit=outputs.tolist(), stage_ram_GiB=(np.array(spec["stage_ram_quarter_GiB"])/4).tolist(),
                stage_ssd_GiB=spec["stage_ssd_GiB"], hop_diameter=int(hops.max()))


def counts(r, d):
    """Exact subset counts by both costs, including empty. No agent actions."""
    hist = np.zeros((int(sum(r))+1, int(sum(d))+1), np.int64)
    hist[0,0] = 1
    for x,y in zip(r,d,strict=True):
        hist[x:,y:] += hist[:-x,:-y].copy()
    return hist.cumsum(0).cumsum(1)


def count_variance(r, d, a, b, both):
    # Differentiate the subset generating polynomial twice at one.
    shape = (sum(r)+1,sum(d)+1)
    z, m, q = np.zeros((3,*shape),np.int64)
    z[0,0] = 1
    for x,y in zip(r,d,strict=True):
        head, tail = np.s_[:-x,:-y], np.s_[x:,y:]
        q[tail] += q[head]+2*m[head]+z[head]
        m[tail] += m[head]+z[head]
        z[tail] += z[head].copy()
    def mean(t):
        return t.cumsum(0).cumsum(1)[a,b]/both
    return float((mean(q)-mean(m)**2).sum())


def capacity(spec, hw):
    r = np.array(spec["stage_ram_quarter_GiB"], dtype=int)
    d = np.array(spec["stage_ssd_GiB"], dtype=int)
    if r.shape != (28,) or d.shape != (28,) or min(r.min(),d.min()) <= 0:
        raise ValueError("Invalid storage units")
    ram = np.array(hw["ram_GiB"])
    ssd = np.array(hw["ssd_GiB"])
    # Round down only for indexing the exact lattice of possible footprint sums.
    a = np.minimum(np.floor(4*ram).astype(int), r.sum())
    b = np.minimum(np.floor(ssd).astype(int), d.sum())
    if a.min() < r.max() or b.min() < d.max():
        raise ValueError("One-stage-per-distinct-node coverage certificate unavailable")
    all_counts = counts(r,d)
    both = all_counts[a,b]
    # Uniform per-column feasible subsets, ignoring row coverage. For each
    # stage count the subsets containing it, then calculate a union bound.
    prob = np.empty((28,32))
    for i in range(28):
        rest = counts(np.delete(r,i), np.delete(d,i))
        prob[i] = rest[a-r[i],b-d[i]]/both
    miss = float(np.prod(1-prob,axis=1).sum())
    # Conditioning independent uniform legal columns on complete coverage
    # gives the globally uniform feasible matrix. No sampling or policy here.
    radius = (np.sqrt(count_variance(r,d,a,b,both)*miss/(1-miss))
              if miss<1 else None)
    # Offline constructive witness. No layout is used or offered to an agent.
    witness = 0
    for stride in range(1,32,2):
        for gap in range(1,32,2):
            place = np.zeros((28,32),bool)
            for k in range(1,33):
                place[np.arange(28),(stride*np.arange(28)+gap*(k-1))%32] = True
                if (place.T@r>a).any() or (place.T@d>b).any():
                    break
                witness = max(witness,k)
    return dict(resource=hw["key"], ram_GiB=ram.sum(), ssd_GiB=ssd.sum(),
                full_nodes=int(((a>=r.sum()) & (b>=d.sum())).sum()),
                ram_independently_binding=int((both<all_counts[-1,b]).sum()),
                ssd_independently_binding=int((both<all_counts[a,-1]).sum()),
                uniform_coverage_witness=witness,
                uniform_coverage_upper_bound=int(min(32,ram.sum()*4/r.sum(),ssd.sum()/d.sum())),
                expected_copies_before_coverage=prob.sum(),
                conditional_mean_error_bound=radius,
                mean_ram_fraction_before_coverage=float((r@prob).sum()/(4*ram.sum())),
                mean_ssd_fraction_before_coverage=float((d@prob).sum()/ssd.sum()),
                coverage_failure_union_bound=min(1.,miss),
                log2_capacity_probability=float(np.log2(both).sum()-896))


def longest_run(mask):
    """Longest consecutive positive sample count for any one AP, not pooled."""
    spans =0
    for column in mask.T:
        changes = np.flatnonzero(np.diff(np.r_[0,column,0]))
        spans = max(spans, int((changes[1::2]-changes[::2]).max(initial=0)))
    return spans


def run(folder):
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    if not folder.is_relative_to((RESULTS/spec["round"]).resolve()):
        raise ValueError("Expected a fresh result path under runs/results/"+spec["round"])
    verified = audit()
    if verified["status"] != "PASS":
        raise ValueError("Original configuration audit failed")
    folder.mkdir(parents=True, exist_ok=False)
    files = [SPEC, Path(__file__), Path(__file__).with_name("environment_b_demand.py"),
             PROJECT/"scripts/native_7200s.py"]
    identity = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
                    python=platform.python_version(), numpy=np.__version__, physical_gs=0,
                    training_updates=0, base_contract=digest(CONFIG/"contract.json"),
                    inputs={p.relative_to(PROJECT).as_posix():digest(p) for p in files})
    dump(folder/"identity.json",identity)
    original = verified["effective_configuration"]
    systems = [scenario(spec,original,k) for k in spec["resource_keys"]]
    storage = []
    for hw in systems:
        dump(folder/f"hardware_{hw['key']}.json",hw)
        storage.append(capacity(spec,hw))
    table(folder/"capacity.csv",storage)
    cross = []
    for key in spec["demand_keys"]:
        stats, rates = trace(spec, key, folder)
        dump(folder/f"demand_{key}.json",stats)
        base = systems[0]
        work = np.array([sum(base["work_CU"][i] for i in s) for s in base["services"]])
        offered = rates @ work
        for hw in systems:
            cpu = np.array(hw["cpu_CU_s"])
            # Diagnostic only: local origin work, not actual task routing.
            local = offered.reshape(-1,4,8).sum(2)/cpu.reshape(4,8).sum(1)
            total = offered.sum(1)/cpu.sum()
            access = offered/cpu
            wireless = rates @ np.array([hw["input_Mbit"][s[0]] for s in hw["services"]])
            cross.append(dict(resource=hw["key"],demand=key,request_hash=stats["prefix_sha256"],
                              mean_work_fraction=total.mean(),p95_work_fraction=np.quantile(total,.95),
                              peak_work_fraction=total.max(),peak_regional_origin_fraction=local.max(),
                              regional_overload_share=(local>1).mean(),peak_ap_origin_fraction=access.max(),
                              origin_overload_share=(access>1).mean(),
                              longest_origin_overload_samples=longest_run(access>1),
                              peak_uplink_fraction=wireless.max()/hw["ap_Mbps"]))
    table(folder/"cross.csv",cross)
    _,dist = graph(spec)
    region = np.arange(32)//8
    same = region[:,None]==region
    report = dict(status="OFFLINE_INPUTS_ONLY",physical_gs=0, keys=len(systems),
                  pairs=len(cross), diameter=int(dist.max()),
                  within_hops=dist[same & (dist>0)].mean(), across_hops=dist[~same].mean(),
                  resource_rank_counts={field:len({tuple(np.argsort(h[field])) for h in systems})
                                        for field in ("cpu_CU_s","ram_GiB","ssd_GiB","link_Mbps_each_direction")},
                  artifacts={p.name:digest(p) for p in sorted(folder.iterdir())})
    dump(folder/"summary.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output.resolve())
