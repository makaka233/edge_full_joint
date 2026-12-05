"""Wait once for the registered launcher to exit, then finalize without polling."""
import argparse
import ctypes
import subprocess
import sys
import traceback
from scripts.exp124_run import ROOT,write,now

def main(pid):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x00100000,0,pid)
    write(ROOT/'completion_handler.json',dict(at=now(),launcher_pid=pid,status='waiting',mode='one process-exit wait; no polling'))
    if handle:
        try:kernel.WaitForSingleObject(handle,0xFFFFFFFF)
        finally:kernel.CloseHandle(handle)
    try:
        completed=subprocess.run([sys.executable,'-B','-m','scripts.exp124_finalize','--require-complete'])
        write(ROOT/'completion_handler.json',dict(at=now(),launcher_pid=pid,
            status='completed' if completed.returncode==0 else 'incomplete_or_failed_no_retry',
            exit_code=completed.returncode,new_physical_GS=0,new_gradients=0))
    except BaseException as exc:
        (ROOT/'after_completion_error.txt').write_text(traceback.format_exc(),encoding='utf8')
        write(ROOT/'completion_handler.json',dict(at=now(),status='failed_no_retry',error=repr(exc)))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True)
    main(parser.parse_args().pid)
