"""Resource and job definitions plus a finite offline comparison on historical counts."""
from itertools import product
import json
from math import prod

import numpy as np

from ..paths import CONFIG
from .city_profile import profile
from .city_f_plan import Planner, seed_full
from .city_value import encode
from .environment_b_build import routes
from .environment_b_design import legal, resources
from .environment_b_pair import require

SPEC = CONFIG/"urban_inference.json"


def city_profile():
    spec = json.loads(SPEC.read_text(encoding="utf8"))
    base = profile()
    hw = base["hardware"]
    hw["key"] = spec["hardware_key"]
    sites = list(map(int, spec["inference_sites"]))
    for n in sites:
        hw["roles"][n] = spec["inference_sites"][str(n)]
    ratings = [spec["machines_CU_s_ram_ssd_GiB"][role] for role in hw["roles"]]
    hw["cpu_CU_s"], hw["ram_GiB"], hw["ssd_GiB"] = map(list,zip(*ratings))
    services = json.loads((CONFIG/"city_workloads.json").read_text(encoding="utf8"))
    model_rows = []
    for chain,old,item in zip(hw["services"],services["services"],spec["services"],strict=True):
        name, off, work, ram, ssd, interfaces = item
        require(name == old["name"] and len(interfaces) == len(chain)-1, "Service order or boundary")
        if off is not None:
            model_rows.append(chain[off])
        for col, value in zip(("work_CU","stage_ram_GiB","stage_ssd_GiB"),(work,ram,ssd)):
            for k, v in zip(chain,value,strict=True):
                require(v > 0, "Resource or service time")
                hw[col][k] = v
        for a,b,shape in zip(chain[:-1],chain[1:],interfaces,strict=True):
            bits = 8*(services["envelope_bytes"]+prod(shape))
            require(0 < bits <= 8*2**23, "Tensor extent")
            hw["output_Mbit"][a] = hw["input_Mbit"][b] = bits/1e6
    # Single, contended device queue. Accelerated work and scalar work compete.
    work = np.repeat(np.asarray(hw["work_CU"],float)[:,None],32,axis=1)
    rate = np.full(28, spec["scalar_relative_rate"],float)
    rate[model_rows] = spec["inference_relative_rate"]
    work[:, sites] /= rate[:,None]
    hw["work_by_host_CU"] = work.tolist()
    require(base["days"] == spec["days"] and spec["schema"] == "urban-shared-inference-v1",
            "Horizon or workload")
    return dict(hardware=hw, urban=spec, days=base["days"],
                demand_keys=[r[3] for r in spec["reference_and_test"]])


def audit_profile(city):
    """Independent empty-network and memory checks, without a request simulation."""
    hw = city["hardware"]
    size,cap = resources(hw)
    link = routes(hw)[2]
    cpu = np.asarray(hw["cpu_CU_s"])
    t = np.asarray(hw["work_by_host_CU"])/cpu
    sites = list(map(int,city["urban"]["inference_sites"]))
    normal = np.setdiff1d(np.arange(32),sites)
    out = []
    for sid, chain in enumerate(hw["services"]):
        entire = size[chain].sum(0)
        full = (entire <= cap).all(axis=1)
        uplink = hw["input_Mbit"][chain[0]]
        duration = uplink*(1/hw["ap_Mbps"]+link) + t[chain].sum(0)
        require(duration.max()<1.5 and full.any(), "No plausible whole-chain reference")
        tag, offset = city["urban"]["services"][sid][:2]
        k = chain[offset] if offset is not None else None
        out.append(dict(service=tag, sid=sid, model=k, full_hosts=int(full.sum()),
            ram=entire[0],ssd=entire[1],whole_special_sites=int(full[sites].sum()),
            max_isolated_ms=duration.max()*1000,
            cpu_only_ms=None if k is None else 1000*t[k,normal].min(),
            accelerated_ms=None if k is None else 1000*t[k,sites].min()))
    return out


def options(city, node):
    """Offline interventions on an inference host. The simulator imposes no such menu."""
    hw = city["hardware"]
    size, cap = resources(hw)
    sets = {(): np.zeros(2)}
    for c,item in zip(hw["services"],city["urban"]["services"],strict=True):
        choices = [c]
        if item[1] is not None:
            choices.append([c[item[1]]])
        for keys,used in list(sets.items()):
            for group in choices:
                total = used+size[group].sum(0)
                if (total <= cap[node]).all():
                    sets[keys+tuple(group)] = total
    return sorted(sets)


def minimize(cost, bill):
    """Three blocks, switching optional and first placement free."""
    constant = cost.sum(axis=0)
    value = cost[0]
    parents = []
    for block in cost[1:]:
        choices = value[:,None]+bill
        parents.append(choices.argmin(0))
        value = block+choices.min(0)
    path = [int(value.argmin())]
    for a in reversed(parents):
        path.insert(0,int(a[path[0]]))
    i = int(constant.argmin())
    require(value.min() <= constant[i]+1e-9,"Constant action excluded")
    return i,path,float(constant[i]),float(value.min())


def plan(city, counts):
    hw = city["hardware"]
    sites = list(map(int,city["urban"]["inference_sites"]))
    # A common CPU fallback, fitted to historical service peaks, remains in every arm.
    fallback = dict(hw)
    for name in ("ram_GiB","ssd_GiB"):
        fallback[name] = [0 if n in sites else v for n,v in enumerate(hw[name])]
    base = seed_full(fallback, counts.sum(1).max(0)[None,:])
    variants = list(product(*(options(city,n) for n in sites)))
    x = np.repeat(base[None],len(variants),axis=0)
    for row, choices in zip(x,variants,strict=True):
        for n,subset in zip(sites,choices,strict=True):
            row[list(subset),n] = True
    require(all(legal(y,hw) for y in x),"Invalid reference")
    whole = np.array([all((y[c] == y[c[0]]).all() for c in hw["services"]) for y in x])
    solver = Planner(hw,dict(flow_increments=4))
    costs = np.stack([solver.score(x,v,1,None) for v in counts])
    by_block = costs.reshape(3,4,len(x)).sum(1)
    # For each old, new pair compute added and removed normalized reservations.
    mask = x[:,:,sites].reshape(len(x),-1).astype(float)
    used = mask*solver.prices[:,sites].ravel()
    common = used@mask.T
    total = used.sum(1)
    bills = .04*(total[None,:]+.25*total[:,None]-1.25*common)
    bills = np.maximum(bills,0)
    np.fill_diagonal(bills,0)
    plans, comparison = {}, {}
    for fixed,adaptive,ids in [("A","C",np.flatnonzero(whole)),("B","D",np.arange(len(x)))]:
        idx,path,s,d = minimize(by_block[:,ids],bills[np.ix_(ids,ids)])
        plans[fixed] = np.repeat(x[ids[[idx]]],12,axis=0)
        plans[adaptive] = np.repeat(x[ids[path]],4,axis=0)
        comparison[adaptive] = dict(fixed=fixed,eligible=len(ids),static_index=int(ids[idx]),
            indices=ids[path].tolist(),proxy_static=s,proxy_adjusted=d,proxy_gain_ms=100*(s-d)/12)
    for a in "CD":
        for i in (0,4,8):
            plans[a+str(i+1)] = np.repeat(plans[a][i:i+1],12,axis=0)
    aliases, unique, seen = {}, {}, {}
    for name,seq in plans.items():
        actual = seen.setdefault(seq.tobytes(),name)
        aliases[name] = actual
        unique[actual] = seq
    details = dict(base=encode(base),sites=sites,comparison=comparison,aliases=aliases,
        variants=variants,block_cost=by_block.tolist(),
        stage_copies=base.sum(1).tolist(),
        counts_by_service=counts.sum(1).tolist(),
        selected={a:[encode(m) for m in seq] for a,seq in unique.items()})
    return unique,details
