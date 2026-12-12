"""Read-only, per-request attribution of the four original city holdouts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import RESULTS
from .city_verify import _check_input
from .environment_b import dump, table
from .environment_b_pair import H, require


SOURCE = RESULTS/"NATIVE7200_ENV_C_20261212"/"study"
PROOF = "ee3ad1208f629094ab1f0f77ffef77fd8a40ba89c095f7240438d22411afaad0"
SCENARIO = "0f1de730d93294b08f769adc84fc406ef93a52c04d1b65cb9b203f9cd6f06077"
ARMS = ("whole5", "split5")


def _verified(path, expected):
    require(digest(path) == expected, f"Historical SHA256 mismatch: {path.name}")
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    return json.loads(path.read_text(encoding="utf8"))


def _counts(batch, hosts, mask, chains):
    """One row per stage. Native host zero means no dispatch, IDs are one-based."""
    s = batch["service"]
    starts = np.array([c[0] for c in chains])[s]
    length = np.array(list(map(len, chains)))[s]
    counts = np.zeros(mask.shape, dtype=np.int64)
    for j in range(3):
        live = length > j
        require(np.array_equal(hosts[:, j] > 0, live), "Missing or extra stage")
        ix = (starts[live]+j)*32 + (hosts[live, j]-1)
        counts += np.bincount(ix, minlength=mask.size).reshape(mask.shape)
    require(not counts[~mask].any(), "Dispatch outside deployment")
    src = np.bincount(s*4+batch["ap"]//8, minlength=40).reshape(10, 4)
    return counts, src


def _idle(counts, deployed):
    total = counts.sum(-1, keepdims=True)
    require((total > 0).all(), "Undefined stage dispatch share")
    return dict(zero=int((deployed & (counts == 0)).sum()),
                lt1=int((deployed & (counts*100 < total)).sum()),
                lt5=int((deployed & (counts*20 < total)).sum()))


def _leaders(counts):
    """Area -1 indicates tied maxima. Never break ties towards the first area."""
    unique = (counts == counts.max(-1, keepdims=True)).sum(-1) == 1
    return np.where(unique, counts.argmax(-1), -1)


def _flips(leaders):
    a, b = leaders[:, 1:], leaders[:, :-1]
    return ((a >= 0) & (b >= 0) & (a != b)).sum((0, 1))


def run(out: Path):
    receipt = _verified(SOURCE/"receipt.json", PROOF)
    hw = _verified(SOURCE/"scenario.json", SCENARIO)["hardware"]
    chains = hw["services"]
    heads = [s[0] for s in chains]
    service = np.repeat(np.arange(10), list(map(len, chains)))
    cpu, work = np.array(hw["cpu_CU_s"]), np.array(hw["work_CU"])
    strong = cpu >= 18
    require(strong.sum() == 6, "Unexpected CPU distribution")
    periods, hotspots, nodes, stages = [], [], [], []
    results = dict(source=str(SOURCE.relative_to(RESULTS)), source_sha256=PROOF,
                   physical_gs=0, training_updates=0, regions=hw["regions"],
                   strong_hosts=np.flatnonzero(strong).tolist(), host_cpu_share=cpu[strong].sum()/cpu.sum(),
                   inputs={}, arms={})
    blocks = {arm: [] for arm in ARMS}
    origin, masks = [], {}
    for day in (23, 33):
        for key in (20261113, 20261117):
            rel = f"day{day}/{key}"
            folder = SOURCE/rel
            hashes = _verified(folder/"hashes.json", receipt["hashes"][rel+"/hashes.json"])
            def load(name):
                return _verified(folder/name, hashes[name])
            batch, info = load("requests.npy"), load("input.json")
            spans = _check_input(batch, info)[:-1]
            require(len(spans) == 29 and (info["day_offset"], info["key"]) == (day, key),
                    "Incorrect holdout")
            verified, plans = load("verified.json"), load("plans.json")
            require(verified["status"] == "PASS" and verified["request_sha256"] == info["abi_sha256"],
                    "Historical request pairing")
            results["inputs"][rel] = {k: hashes[k] for k in hashes if k == "requests.npy" or
                                       k in [a+t for a in ARMS for t in ("_terminal.npy", "_hosts.npy")]}
            for arm in ARMS:
                hosts, ends = load(arm+"_hosts.npy"), load(arm+"_terminal.npy")
                ref = verified["arms"][arm]
                require(hosts.shape == (len(batch), 3) and hosts.dtype == np.uint8 and
                        hosts.max() <= 32 and ends.shape == batch.shape, "Invalid trace dimensions")
                require(len(plans[arm]) == len(spans) and len(set(plans[arm])) == 1,
                        "Expected constant placement")
                mask = np.unpackbits(np.frombuffer(bytes.fromhex(plans[arm][0]), dtype="u1")).reshape(28,32).astype(bool)
                require((mask.sum(1) == 5).all() and np.array_equal(masks.setdefault(arm, mask), mask)
                        and sha256(np.repeat(mask[None], len(spans), 0)).hexdigest() == ref["layout_sha256"],
                        "Placement identity")
                count = spans[-1].stop
                dt = ends[:count] - batch["t"][:count]
                require(ref["completed"] == ref["arrived"] == count and dt.min() >= 0 and
                        dt.max() <= 1.50000001 and abs(dt.mean()*1000-ref["completed_ms"]) < 1e-7,
                        "Incomplete or inconsistent terminal record")
                part, source = [], []
                for gs, sl in enumerate(spans, 1):
                    c, orig = _counts(batch[sl], hosts[sl], mask, chains)
                    require(np.array_equal(c.sum(1), orig.sum(1)[service]), "Stage coverage")
                    part.append(c)
                    source.append(orig)
                    first = c[heads].reshape(10,4,8).sum(2)
                    cross = np.count_nonzero(batch["ap"][sl]//8 != (hosts[sl,0]-1)//8)
                    regional = (work @ c).reshape(4,8).sum(1)
                    fields = dict(day=day, key=key, arm=arm, gs=gs)
                    periods.append(dict(**fields, requests=int(orig.sum()), cross_first=int(cross),
                        top_origin=int(_leaders(orig.sum(0))), top_first=int(_leaders(first.sum(0))),
                        strong_work=(work @ c[:,strong]).sum()/regional.sum(), **_idle(c,mask)))
                    for i in range(4):
                        incoming = orig[:,i][service] @ work
                        budget = cpu[8*i:8*i+8].sum()*H
                        hotspots.append(dict(**fields, area=hw["regions"][i], arrivals=orig[:,i].sum(),
                            first_dispatches=first[:,i].sum(), source_cu=incoming, assigned_cu=regional[i],
                            source_pressure=incoming/budget, assigned_pressure=regional[i]/budget))
                blocks[arm].append(part)
                if arm == ARMS[0]:
                    origin.append(source)

    origin = np.asarray(origin)
    results["unique_requests"] = int(origin.sum())
    for arm, mask in masks.items():
        c = np.asarray(blocks[arm])
        total = c.sum((0,1))
        loc = c.reshape(4,29,28,4,8).sum(-1)
        rows = [p for p in periods if p["arm"] == arm]
        billed = work @ total
        ram = np.asarray(hw["ram_GiB"]) - np.asarray(hw["stage_ram_GiB"]) @ mask
        ssd = np.asarray(hw["ssd_GiB"]) - np.asarray(hw["stage_ssd_GiB"]) @ mask
        require(ram.min() >= 0 and ssd.min() >= 0, "Invalid site occupation")
        results["arms"][arm] = dict(dispatches=int(total.sum()), work_cu=billed.sum(),
            strong_work_share=billed[strong].sum()/billed.sum(), strong_ram_left=ram[strong].sum(),
            strong_ssd_left=ssd[strong].sum(), pooled_idle=_idle(total, mask),
            replica_windows=len(rows)*int(mask.sum()), window_idle=_idle(c, mask),
            cross_first_fraction=sum(r["cross_first"] for r in rows)/origin.sum(),
            leaders={k:[sum(r[k] == n for r in rows) for n in (0,1,2,3,-1)]
                     for k in ("top_origin", "top_first")})
        for j in range(32):
            nodes.append(dict(arm=arm, host=j, cpu=cpu[j], replicas=int(mask[:,j].sum()),
                free_ram=ram[j], free_ssd=ssd[j], dispatches=total[:,j].sum(), assigned_cu=billed[j],
                share=billed[j]/billed.sum(), peak_2h=(c[:,:,:,j] @ work).max()/(H*cpu[j])))
        src_top, dst_top, node_top = _leaders(origin), _leaders(loc), _leaders(c)
        src_changes, dst_changes, node_changes = map(_flips, (src_top, dst_top, node_top))
        for k, sid in enumerate(service):
            j = int(total[k].argmax())
            leaders = {key+"_"+name:int(np.sum(arr == i)) for i,name in enumerate(hw["regions"])
                       for key,arr in (("origin", src_top[:,:,sid]), ("destination",dst_top[:,:,k]))}
            stages.append(dict(arm=arm, service=sid, stage=k, work=work[k], requests=total[k].sum(),
                strong_fraction=total[k,strong].sum()/total[k].sum(), top_host=j,
                top_share=total[k,j]/total[k].sum(), **_idle(total[k], mask[k]), **leaders,
                origin_changes=src_changes[sid], region_changes=dst_changes[k],
                host_changes=node_changes[k], origin_ties=(src_top[:,:,sid]<0).sum(),
                region_ties=(dst_top[:,:,k]<0).sum(), host_ties=(node_top[:,:,k]<0).sum()))
    for name, items in (("nodes", nodes), ("periods", periods), ("stages", stages), ("hotspots", hotspots)):
        table(out/f"history_{name}.csv", items)
    dump(out/"history_summary.json", results)
    return results
