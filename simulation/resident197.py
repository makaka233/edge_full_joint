"""Count physical private working-set pages of the imported operator runtimes.

Warm process snapshot only. No tenants or CPU work are inferred from this count.
Run each combination in its own interpreter. Windows x64 only.
"""
import ctypes
from ctypes import wintypes
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

RUNTIMES = [
    'PIL.Image', 'PIL.ImageFilter', 'PIL.Image',
    'PIL.Image scipy.ndimage','PIL.Image scipy.ndimage','torch',
    'torch','torch','torch','numpy','scipy.sparse','torch',
    'torch','torch','torch','scipy.ndimage','numpy','PIL.Image scipy.ndimage',
    'torch','scipy.ndimage','numpy','lzma hashlib'
]

def private_bytes():
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    query=ctypes.WinDLL("psapi",use_last_error=True).QueryWorkingSet
    query.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    info=(ctypes.c_ubyte*64)()
    kernel.GetSystemInfo(ctypes.byref(info))
    size=ctypes.c_uint32.from_buffer(info,4).value
    assert size==4096 and ctypes.sizeof(ctypes.c_size_t)==8
    # PSAPI_WORKING_SET_BLOCK bit 8 is Shared. Counting only pages
    # not marked shareable omits shared libraries and file-backed text.
    buf=(ctypes.c_size_t*262144)()
    if not query(kernel.GetCurrentProcess(),ctypes.byref(buf),ctypes.sizeof(buf)):
        raise ctypes.WinError(ctypes.get_last_error())
    return sum(1 for w in buf[1:buf[0]+1] if not w&256)*size

def child(name):
    for mod in name.split():importlib.import_module(mod)
    if name=='torch':
        import torch
        torch.set_num_threads(1)
        with torch.inference_mode():torch.ones((32,32))@torch.ones((32,32))
    private_bytes()
    print(private_bytes())

def main():
    if sys.argv[1:]:
        child(sys.argv[1]);return
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    results={}
    for name in sorted(set(RUNTIMES)):
        opts=[sys.executable,'-B',__file__,name]
        results[name]=[int(subprocess.check_output(opts,env=env)) for _ in range(3)]
    values=[statistics.median(results[name])/2**20 for name in RUNTIMES]
    path=Path("runs/results/REBUILD197/profiles/private.json")
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(dict(samples=results,MiB=values,imports=RUNTIMES),indent=2))
    print(values)
if __name__=='__main__':main()
