"""Zero-GS resource preflight regressions; never import the native engine."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import ctypes
from types import SimpleNamespace
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=spec_from_file_location('native_preflight_under_test',ROOT/
    'research/NATIVE_7200S_BACKUP_20261211/source/scripts/preflight_official.py')
preflight=module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)
GIB=1<<30


@pytest.fixture
def resources(monkeypatch):
    # Dependency availability is not the subject of resource-boundary tests.
    for name in ('numpy','torch','scipy'):
        monkeypatch.setitem(sys.modules,name,SimpleNamespace(__version__='test'))
    monkeypatch.setattr(preflight,'WINDOWS',False)
    monkeypatch.setattr(preflight,'host_memory_total',lambda:16*GIB)
    monkeypatch.setattr(preflight,'windows_memory',lambda:None)
    monkeypatch.setattr(preflight,'cgroup_mem_limit',lambda:None)
    monkeypatch.setattr(preflight,'cgroup_cpu_quota',lambda:None)
    monkeypatch.setattr(preflight.os,'cpu_count',lambda:8)
    monkeypatch.setattr(preflight.shutil,'disk_usage',lambda _:SimpleNamespace(free=100*GIB))
    return monkeypatch


def test_linux_cgroup_memory_and_cpu_limits_win_over_host(resources,tmp_path):
    resources.setattr(preflight,'cgroup_mem_limit',lambda:4*GIB)
    resources.setattr(preflight,'cgroup_cpu_quota',lambda:1.5)
    result=preflight.check(tmp_path)
    assert result['host_memory_gib']==16
    assert result['memory_gib']==4
    assert result['cpu_count']==1.5
    assert result['status']=='NOT_READY'
    assert any('Memory 4.0' in x for x in result['failures'])
    assert any('CPU logical cores' in x for x in result['failures'])


def test_unknown_host_memory_cannot_be_rescued_by_cgroup_limit(resources,tmp_path):
    resources.setattr(preflight,'host_memory_total',lambda:None)
    resources.setattr(preflight,'cgroup_mem_limit',lambda:16*GIB)
    result=preflight.check(tmp_path)
    assert result['status']=='NOT_READY'
    assert any('Host physical memory' in x for x in result['failures'])


def test_windows_checks_available_memory_not_only_installed_ram(resources,tmp_path):
    resources.setattr(preflight,'WINDOWS',True)
    resources.setattr(preflight,'windows_memory',lambda:{'total':16*GIB,'available':4*GIB})
    result=preflight.check(tmp_path)
    assert result['host_memory_gib']==16
    assert result['available_memory_gib']==4
    assert result['available_memory_requirement_gib']==8
    assert result['memory_source']=='GlobalMemoryStatusEx'
    assert result['status']=='NOT_READY'
    assert any('Available memory 4.0' in x for x in result['failures'])


def test_windows_unknown_available_memory_is_not_ready(resources,tmp_path):
    resources.setattr(preflight,'WINDOWS',True)
    result=preflight.check(tmp_path)
    assert result['status']=='NOT_READY'
    assert any('Available Windows physical memory' in x for x in result['failures'])


def test_ready_describes_resources_only(resources,tmp_path):
    resources.setattr(preflight,'WINDOWS',True)
    resources.setattr(preflight,'windows_memory',lambda:{'total':16*GIB,'available':12*GIB})
    result=preflight.check(tmp_path)
    assert result['status']=='READY'
    assert result['physical_execution'] is False
    assert 'not simulator or training acceptance' in result['status_scope']


@pytest.mark.parametrize('value',[-1,float('nan'),float('inf')])
def test_bad_thresholds_fail_before_creating_output(resources,tmp_path,value):
    output=tmp_path/'must_not_exist'
    with pytest.raises(ValueError,match='finite and nonnegative'):
        preflight.check(output,min_memory_gib=value)
    assert not output.exists()


@pytest.mark.parametrize('ok,total,available,expected',[
    (1,16*GIB,6*GIB,{'total':16*GIB,'available':6*GIB}),
    (0,16*GIB,6*GIB,None),
    (1,0,0,None),
    (1,16*GIB,17*GIB,None),
])
def test_win32_query_validates_api_result(monkeypatch,ok,total,available,expected):
    class Query:
        def __call__(self,pointer):
            value=pointer._obj
            assert value.length==ctypes.sizeof(value)
            value.total=total
            value.available=available
            return ok
    query=Query()
    monkeypatch.setattr(preflight,'WINDOWS',True)
    monkeypatch.setattr(ctypes,'windll',SimpleNamespace(kernel32=
        SimpleNamespace(GlobalMemoryStatusEx=query)),raising=False)
    assert preflight.windows_memory()==expected
    assert query.argtypes and query.restype
