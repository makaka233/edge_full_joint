"""Isolated Env B physics probe, bound to the previous offline input audit."""
import ctypes as ct
from collections import deque
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from ..configuration import audit, digest
from ..paths import NATIVE, RESULTS
from .environment_b import SPEC, dump, scenario

ROUND = "NATIVE7200_ENV_B_PHYSICS_20261212"
PREVIEW = RESULTS/"NATIVE7200_ENV_B_20261212"/"verified"
PROBE = Path(__file__).with_name("environment_b_probe.cpp")
COMPILER = RESULTS/"NATIVE_7200S_WINDOWS"/"toolchain"/"ziglang"/"zig.exe"
SUMMARY = "ea5cfaf04ba0f374eb7b68bee4a2b73b3102890eb84d2ea23795f8f1bc007fee"


def inputs(hardware=2026121201):
    check = audit()
    if check["status"] != "PASS" or digest(PREVIEW/"summary.json") != SUMMARY:
        raise ValueError("Reference sources or Env B receipt changed")
    spec = json.loads(SPEC.read_text())
    receipt = json.loads((PREVIEW/"summary.json").read_text())
    for name, expected in receipt["artifacts"].items():
        if digest(PREVIEW/name) != expected:
            raise ValueError("Env B input changed: "+name)
    if digest(SPEC) != json.loads((PREVIEW/"identity.json").read_text())["inputs"]["configs/native7200/environment_b_preview.json"]:
        raise ValueError("Preview configuration differs")
    effective = check["effective_configuration"]
    if hardware not in spec["resource_keys"]:
        raise ValueError("Unregistered hardware")
    hw = json.loads((PREVIEW/f"hardware_{hardware}.json").read_text())
    if hw != json.loads(json.dumps(scenario(spec,effective,hardware))):
        raise ValueError("Hardware regeneration mismatch")
    return spec,hw,effective


def routes(hw):
    """Unit edge weights. Break equal-hop ties by ascending neighbor index."""
    graph = [[] for _ in range(32)]
    for e,(a,b) in enumerate(hw["edges"]):
        graph[a].append((b,2*e))
        graph[b].append((a,2*e+1))
    bw = np.repeat(hw["link_Mbps_each_direction"],2)
    path = np.full((32,32,6),-1,int)
    length = np.zeros((32,32),int)
    delay = np.zeros((32,32))
    for i in range(32):
        seen = {i}
        fringe = deque([(i,[])])
        while fringe:
            j,p = fringe.popleft()
            if len(p)>6:
                raise ValueError("Path exceeds engine ABI")
            path[i,j,:len(p)] = p
            length[i,j] = len(p)
            delay[i,j] = sum(1/bw[e] for e in p)
            for v,e in sorted(graph[j]):
                if v not in seen:
                    fringe.append((v,p+[e]))
                    seen.add(v)
        if len(seen)!=32:
            raise ValueError("Disconnected graph")
    return length,path,delay,bw


def tables(hw,effective):
    n,p,t,bw = routes(hw)
    values = dict(effective["compiled_tables"])
    values.update(CPU=hw["cpu_CU_s"],WORK=hw["work_CU"],INPUT=hw["input_Mbit"],
                  OUTPUT=hw["output_Mbit"],BANDWIDTH=bw.tolist(),ROUTE_L=n.tolist(),
                  ROUTE=p.tolist(),PATH_TIME=t.tolist())
    return values


def header(values):
    lines = ["#pragma once","#include <cstdint>","namespace model {"]
    for key, data in values.items():
        dtype = {"ROUTE_L":"uint8_t","ROUTE":"int16_t"}.get(key,
                 "int" if key in ("A_HOSTS","B_HOSTS","START","LEN","STAGES") else "double")
        shape = "".join(f"[{n}]" for n in np.shape(data))
        literal = json.dumps(data,allow_nan=False).replace("[","{").replace("]","}")
        lines.append(f"constexpr {dtype} {key}{shape} = {literal};")
    return "\n".join(lines+["}",""])


def verify_tables(lib, hw):
    # Read all capacities from a living engine. Verify hop counts with Floyd
    # independently of the BFS above, and reconstruct paths from compiled IDs.
    data = np.zeros(168+84+32*32*8,np.float64)
    lib.eb_tables.argtypes = [ct.c_void_p]
    if lib.eb_tables(data.ctypes.data):
        raise ValueError("ABI or deadline mismatch")
    cap = np.r_[hw["cpu_CU_s"],np.repeat(hw["link_Mbps_each_direction"],2),np.full(32,hw["ap_Mbps"])]
    np.testing.assert_array_equal(data[:168],cap)
    np.testing.assert_array_equal(data[168:252].reshape(28,3),
                                  np.column_stack([hw["work_CU"],hw["input_Mbit"],hw["output_Mbit"]]))
    actual = data[252:].reshape(32,32,8)
    adj = np.full((32,32),1000)
    np.fill_diagonal(adj,0)
    directed = []
    for a,b in hw["edges"]:
        directed.extend([(a,b),(b,a)])
        adj[a,b]=adj[b,a]=1
    for k in range(32):
        adj = np.minimum(adj,adj[:,k,None]+adj[None,k,:])
    np.testing.assert_array_equal(actual[:,:,1],adj)
    for i,j in np.ndindex(32,32):
        src = i
        seconds = 0.
        for pos,edge in enumerate(actual[i,j,2:].astype(int)):
            if pos>=adj[i,j]:
                if edge!=-1:
                    raise ValueError("Invalid padding")
                continue
            if not 0<=edge<104 or directed[edge][0]!=src:
                raise ValueError("Broken directed path")
            src = directed[edge][1]
            seconds += 1/cap[32+edge]
        if src!=j or abs(seconds-actual[i,j,0])>1e-14:
            raise ValueError("Compiled path time differs")
    np.testing.assert_array_equal(actual[:,:,2:],routes(hw)[1])
    return actual[:,:,0].copy()


def compile_probe(out,hw,effective,*,transfer=False,prototype=False,urban_loop=False):
    out.mkdir(exist_ok=False)
    for name in ("native_api.cpp","native_exact.cpp"):
        shutil.copyfile(NATIVE/name,out/name)
        if digest(out/name)!=digest(NATIVE/name):
            raise ValueError("Kernel source copy mismatch")
    shutil.copyfile(PROBE,out/PROBE.name)
    if transfer:
        # Only the private build copy receives a read-only observation hook.
        path = out/"native_exact.cpp"
        kernel = path.read_bytes()
        anchor = b"void add(int idx,double work,int owner,int hop){"
        if kernel.count(anchor)!=1:
            raise ValueError("Unknown native resource admission point")
        hook = PROBE.with_name("environment_b_transfer.hpp").read_bytes()
        path.write_bytes(hook+b"\n"+kernel.replace(anchor,anchor+
            b"\n  if(eb_trace) eb_admit(R(owner),now,idx,hop,work);"))
    values = tables(hw,effective)
    if prototype:
        if not transfer:
            raise ValueError("Prototype requires dispatch observations")
        from .prototype_build import specialize
        specialize(out,values,hw)
    if urban_loop:
        if not prototype:
            raise ValueError("Online collection needs the urban probe")
        from .urban_dst_native import enable_collection
        enable_collection(out)
    (out/"scenario.hpp").write_text(header(values),encoding="ascii")
    dll = out/"env_b_probe.dll"
    command = [str(COMPILER),"c++","-O3","-std=c++17","-shared",PROBE.name,"-o",dll.name]
    with (out/"build.log").open("xb") as f:
        subprocess.run(command,cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True)
    lib = ct.CDLL(str(dll))
    delay = verify_tables(lib,hw)
    x = np.eye(28,32,dtype=np.uint8)
    lib.eb_probe.argtypes = [ct.c_void_p]
    lib.eb_probe.restype = ct.c_double
    observed = lib.eb_probe(x.ctypes.data)
    expected = hw["input_Mbit"][0]/hw["ap_Mbps"]
    prev = 31
    for stage in hw["services"][0]:
        work = hw["work_by_host_CU"][stage][stage] if prototype else hw["work_CU"][stage]
        expected += hw["input_Mbit"][stage]*delay[prev,stage]+work/hw["cpu_CU_s"][stage]
        prev = stage
    if abs(observed-expected)>1e-9:
        raise ValueError(f"Single request: {observed} vs {expected}")
    record = dict(compiler=digest(COMPILER),arguments=command[1:],hardware_key=hw["key"],
                  source_header=digest(out/"scenario.hpp"),probe=digest(PROBE),
                  dll=digest(dll),kernel=digest(NATIVE/"native_exact.cpp"),api=digest(NATIVE/"native_api.cpp"),
                  compiled_routes_verified=1024,probe_seconds=observed,analytic_seconds=expected)
    if transfer:
        record["instrumented_kernel"] = digest(out/"native_exact.cpp")
        record["observation_header"] = digest(PROBE.with_name("environment_b_transfer.hpp"))
    if prototype:
        record.update(compiled_api=digest(out/"native_api.cpp"), compiled_probe=digest(out/PROBE.name))
    dump(out/"receipt.json",record)
    return lib,delay
