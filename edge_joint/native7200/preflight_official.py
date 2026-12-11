#!/usr/bin/env python3
"""Environment check before costly 20rps 168/336 engineering acceptance.

Resource checks protect evidence against OOM/disk exhaustion; they are not
physical hard constraints or learner action masks. Can be overridden explicitly.
"""
from __future__ import annotations
import argparse,json,math,os,platform,shutil,sys
from pathlib import Path

from .paths import PROJECT as ROOT, RESULTS
WINDOWS=os.name=='nt'


def linux_mem_total():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal:'):return int(line.split()[1])*1024
    except Exception:pass
    return None


def windows_memory():
    """Read physical memory through Win32; no WMI service or extra package."""
    if not WINDOWS:
        return None
    import ctypes
    from ctypes import wintypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in
            ('total', 'available', 'page_total', 'page_available',
             'virtual_total', 'virtual_available', 'extended_available')]
    value = MemoryStatus()
    value.length = ctypes.sizeof(value)
    try:
        query=ctypes.windll.kernel32.GlobalMemoryStatusEx
        query.argtypes=[ctypes.POINTER(MemoryStatus)]
        query.restype=wintypes.BOOL
        ok=query(ctypes.byref(value))
    except (AttributeError,OSError):
        return None
    if not ok or not value.total or value.available>value.total:
        return None
    return {'total': value.total, 'available': value.available}


def host_memory_total():
    if WINDOWS:
        memory = windows_memory()
        return memory['total'] if memory else None
    return linux_mem_total()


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
    host=host_memory_total()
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
    if any(not math.isfinite(v) or v<0 for v in
           (min_memory_gib,min_disk_gib,minimum_cpu)):
        raise ValueError('Resource thresholds must be finite and nonnegative')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    host=host_memory_total();limit=cgroup_mem_limit()
    totals=[v for v in (host,limit) if v is not None]
    memory=min(totals) if totals else None
    free=shutil.disk_usage(directory).free
    host_cpus=os.cpu_count() or 1
    quota=cgroup_cpu_quota()
    cpus=min(host_cpus,quota) if quota is not None else host_cpus
    import numpy,torch,scipy
    checked=dict(status='READY',scope='Official exact 20req/s, 168+336 GS x Seed13/14',
                 status_scope='Resource thresholds only; not simulator or training acceptance',
                 physical_execution=False,
                 real_physical_seconds=7200,physical_GS_per_seed=504,
                 total_physical_GS=1008,approx_nominal_requests=145152000,
                 cpu_count=cpus,host_cpu_count=host_cpus,cgroup_cpu_quota=quota,host_memory_gib=None if host is None else round(host/2**30,2),
                 cgroup_memory_limit_gib=None if limit is None else round(limit/2**30,2),
                 memory_gib=None if memory is None else round(memory/2**30,2),
                 disk_free_gib=round(free/2**30,2),python=sys.version.split()[0],
                 numpy=numpy.__version__,torch=torch.__version__,scipy=scipy.__version__,
                 platform=platform.platform(),requirements=dict(min_memory_gib=min_memory_gib,
                     min_disk_gib=min_disk_gib,min_cpu=minimum_cpu),failures=[])
    win_memory=windows_memory()
    checked['available_memory_gib']=(round(win_memory['available']/2**30,2)
                                    if win_memory else None)
    checked['memory_source']='GlobalMemoryStatusEx' if WINDOWS else '/proc/meminfo + cgroup'
    checked['available_memory_requirement_gib']=min_memory_gib if WINDOWS else None
    if host is None:
        checked['failures'].append('Host physical memory could not be determined')
    if memory is None:
        checked['failures'].append('Effective physical memory could not be determined')
    elif memory/2**30<min_memory_gib:
        checked['failures'].append(f'Memory {memory/2**30:.1f} GiB < {min_memory_gib}')
    if WINDOWS and win_memory is None:
        checked['failures'].append('Available Windows physical memory could not be determined')
    elif win_memory and win_memory['available']/2**30<min_memory_gib:
        checked['failures'].append(f'Available memory {win_memory["available"]/2**30:.1f} GiB < {min_memory_gib}')
    if free/2**30<min_disk_gib:
        checked['failures'].append(f'Free disk {free/2**30:.1f} GiB < {min_disk_gib}')
    if cpus<minimum_cpu:
        checked['failures'].append(f'CPU logical cores {cpus} < {minimum_cpu}')
    if checked['failures']:checked['status']='NOT_READY'
    return checked


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',default=str(RESULTS/'NATIVE7200_PREFLIGHT'))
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
        args.output.write_text(body,encoding='utf-8')
    return int(args.enforce and result['status']!='READY')

if __name__=='__main__':raise SystemExit(main())
