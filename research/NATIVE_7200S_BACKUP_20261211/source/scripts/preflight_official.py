#!/usr/bin/env python3
"""Environment check before costly 20rps 168/336 engineering acceptance.

Resource checks protect evidence against OOM/disk exhaustion; they are not
physical hard constraints or learner action masks. Can be overridden explicitly.
"""
from __future__ import annotations
import argparse,json,os,platform,shutil,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def linux_mem_total():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal:'):return int(line.split()[1])*1024
    except Exception:pass
    return None


def cgroup_mem_limit():
    """Return actual container quota if finite; ignore host MemTotal inflation."""
    for path in ('/sys/fs/cgroup/memory.max',
                 '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            raw=Path(path).read_text().strip()
            if raw=='max':continue
            size=int(raw)
            # cgroup v1 unlimited may report an effectively-infinite sentinel.
            if 0<size<2**60:return size
        except (OSError,ValueError):pass
    return None


def effective_memory_total():
    host=linux_mem_total()
    cgroup=cgroup_mem_limit()
    values=[v for v in (host,cgroup) if v is not None]
    return min(values) if values else None


def cgroup_cpu_quota():
    """CPU capacity from cgroup v2 cpu.max, or v1 cfs quota/period."""
    try:
        quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota!='max' and float(period)>0:return float(quota)/float(period)
    except (OSError,ValueError):pass
    try:
        quota=int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text())
        period=int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text())
        if quota>0 and period>0:return quota/period
    except (OSError,ValueError):pass
    return None


def check(directory,*,min_memory_gib=8,min_disk_gib=8,minimum_cpu=2):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    host=linux_mem_total();limit=cgroup_mem_limit()
    memory=effective_memory_total();free=shutil.disk_usage(directory).free
    host_cpus=os.cpu_count() or 1
    quota=cgroup_cpu_quota()
    cpus=min(host_cpus,quota) if quota is not None else host_cpus
    import numpy,torch,scipy
    checked=dict(status='READY',scope='Official exact 20req/s, 168+336 GS x Seed13/14',
                 real_physical_seconds=7200,physical_GS_per_seed=504,
                 total_physical_GS=1008,approx_nominal_requests=145152000,
                 cpu_count=cpus,host_cpu_count=host_cpus,cgroup_cpu_quota=quota,host_memory_gib=None if host is None else round(host/2**30,2),
                 cgroup_memory_limit_gib=None if limit is None else round(limit/2**30,2),
                 memory_gib=None if memory is None else round(memory/2**30,2),
                 disk_free_gib=round(free/2**30,2),python=sys.version.split()[0],
                 numpy=numpy.__version__,torch=torch.__version__,scipy=scipy.__version__,
                 platform=platform.platform(),requirements=dict(min_memory_gib=min_memory_gib,
                     min_disk_gib=min_disk_gib,min_cpu=minimum_cpu),failures=[])
    if memory is not None and memory/2**30<min_memory_gib:
        checked['failures'].append(f'Memory {memory/2**30:.1f} GiB < {min_memory_gib}')
    if free/2**30<min_disk_gib:
        checked['failures'].append(f'Free disk {free/2**30:.1f} GiB < {min_disk_gib}')
    if cpus<minimum_cpu:
        checked['failures'].append(f'CPU logical cores {cpus} < {minimum_cpu}')
    if checked['failures']:checked['status']='NOT_READY'
    return checked


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',default=str(ROOT/'results'))
    parser.add_argument('--min-memory-gib',type=float,default=8.)
    parser.add_argument('--min-disk-gib',type=float,default=8.)
    parser.add_argument('--min-cpu',type=int,default=2)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--enforce',action='store_true')
    args=parser.parse_args()
    result=check(args.directory,min_memory_gib=args.min_memory_gib,
                 min_disk_gib=args.min_disk_gib,minimum_cpu=args.min_cpu)
    body=json.dumps(result,indent=2,ensure_ascii=False)+'\n'
    print(body)
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(body)
    return int(args.enforce and result['status']!='READY')

if __name__=='__main__':raise SystemExit(main())
