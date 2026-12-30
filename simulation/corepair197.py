"""Windows CPU-set discovery and affinity confined to the calling probe process.

https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-system_cpu_set_information
https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setprocessaffinitymask
"""
import ctypes as ct
import struct


class CorePair:
    def __init__(self):
        dll = self.dll = ct.WinDLL('kernel32', use_last_error=True)
        dll.GetCurrentProcess.restype = ct.c_void_p
        self.handle = ct.c_void_p(dll.GetCurrentProcess())
        self.original = self.mask()
        size = ct.c_uint32()
        read = dll.GetSystemCpuSetInformation
        read(None, 0, ct.byref(size), self.handle, 0)
        if not size.value:
            raise ct.WinError(ct.get_last_error())
        data = ct.create_string_buffer(size.value)
        if not read(data, size, ct.byref(size), self.handle, 0):
            raise ct.WinError(ct.get_last_error())
        offset = 0
        inventory = []
        while offset < size.value:
            length, kind = struct.unpack_from('<II', data, offset)
            if length < 8 or offset + length > size.value:
                raise ValueError('invalid CPU set header')
            if kind == 0:
                keys = ('id','group','logical','core','llc','numa','efficiency','flags')
                inventory.append(dict(zip(keys, struct.unpack_from('<IH6B', data, offset+8))))
            offset += length
        if {s['group'] for s in inventory} != {0}:
            raise RuntimeError('single processor group required')
        eligible = [s for s in inventory if not s['flags'] & 10 and
                    self.original & (1 << s['logical'])]
        classes = sorted(set(s['efficiency'] for s in eligible))
        if len(classes) < 2:
            raise RuntimeError(f'no Windows CPU class distinction: {classes}')
        self.selected = {}
        for key, cls in [('E',classes[0]), ('P',classes[-1])]:
            candidates = sorted((s for s in eligible if s['efficiency']==cls),
                                key=lambda s: s['logical'])
            self.selected[key] = candidates[len(candidates)//2]
        self.meta = dict(inventory=inventory, original_mask=self.original, selected=self.selected,
                         method='Group 0. Middle logical ID in lowest and highest EfficiencyClass. '
                         'No allocated or real-time sets. Fixed one logical CPU. Alternating order by stage.')

    def mask(self):
        p, system = ct.c_size_t(), ct.c_size_t()
        if not self.dll.GetProcessAffinityMask(self.handle, ct.byref(p), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        return p.value

    def set_mask(self, mask):
        if not self.dll.SetProcessAffinityMask(self.handle, ct.c_size_t(mask)):
            raise ct.WinError(ct.get_last_error())
        if self.mask() != mask:
            raise RuntimeError('incorrect process mask')

    def pin(self, label):
        self.set_mask(1 << self.selected[label]['logical'])

    def check(self, label):
        current = self.dll.GetCurrentProcessorNumber()
        if current != self.selected[label]['logical']:
            raise RuntimeError('thread not running on target CPU')

    def restore(self):
        self.set_mask(self.original)
