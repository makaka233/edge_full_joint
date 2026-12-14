"""Configuration authority and binary load gates; zero physical simulation.

Fabricated build artifacts below test integrity rejection only and are never
loaded or represented as a compiled/validated simulator.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from simulation.native import configuration as cfg


@pytest.fixture
def source_copy(tmp_path):
    project = tmp_path / 'project'
    for name in cfg.FILES:
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cfg.PROJECT / name, target)
    return project


@pytest.fixture
def fake_build(tmp_path):
    folder = tmp_path / 'test_only_build'
    folder.mkdir()
    names = ('fast_exact.dll', 'native_exact.exe') if os.name == 'nt' else ('libfast_exact.so', 'native_exact')
    for name in names:
        (folder / name).write_bytes(b'NOT_A_BINARY: synthetic integrity fixture')
    manifest = dict(status='BUILT_AND_ZERO_ARRIVAL_CHECKED', compiler_version_returncode=0, scalar_inference=True,
                    sources={name: cfg.digest(cfg.PROJECT / 'simulation/native' / name) for name in cfg.CPP_SOURCES},
                    artifacts={name: cfg.digest(folder / name) for name in names})
    (folder / 'build_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return folder


def test_configuration_is_standard_library_only_and_complete():
    code = (
        "import sys; from simulation.native.configuration import validate_configuration; "
        "r=validate_configuration(); "
        "assert r['status']=='PASS'; "
        "assert not any(n in sys.modules for n in ('numpy','torch')); "
        "assert 'simulation.environment' not in sys.modules; "
        "print(len(r['source_sha256']))"
    )
    result = subprocess.run([sys.executable, '-B', '-S', '-c', code], cwd=cfg.PROJECT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == len(cfg.FILES)


def test_effective_values_and_units_are_exported_without_recalculation():
    report = cfg.validate_configuration()
    effective = report['effective_configuration']
    assert effective['demand']['H_seconds'] == 7200
    assert effective['demand']['DAY_seconds'] == 86400
    assert effective['demand']['lifecycle']['initial'] == 3500
    assert effective['demand']['regime_and_clipping']['hot_region_gain'] == 1.65
    assert effective['costs_and_reward']['holding_weight'] == .08
    assert effective['costs_and_reward']['switch_weight'] == .04
    assert effective['costs_and_reward']['removal_ratio'] == .25
    assert 'timeout_penalty_seconds' not in effective['costs_and_reward']
    assert effective['costs_and_reward']['delay_metric'] == 'completed_e2e'
    assert effective['native_time_and_wireless']['cpu_allocation']=='finish_pf'
    assert effective['native_time_and_wireless']['cpu_reference_work']==min(effective['compiled_tables']['WORK'])
    assert effective['storage']['unit'] == 'RAM GiB, SSD MB'
    assert effective['demand']['default_mode'] == 'evolving'
    assert effective['demand']['evolving']['regional_hours'] == 72
    assert len(effective['storage']['values']['RAM_STAGE']) == 28
    assert len(effective['storage']['values']['SSD_NODE']) == 32
    assert len(effective['compiled_tables']['ROUTE']) == 32
    assert effective['runtime_CLI_controls']['training/trainer.py']
    for filename, key in [('environment', 'configured_environment'),
                          ('services', 'configured_services'), ('training', 'training_defaults')]:
        path = cfg.PROJECT / 'configs' / f'{filename}.yaml'
        assert effective[key] == json.loads(path.read_bytes())


@pytest.mark.parametrize('relative,before,after', [
    ('configs/training.yaml', '"holding_weight": 0.08', '"holding_weight": 0.09'),
    ('configs/services.yaml', '0.001024', '0.001025'),
    ('configs/environment.yaml', '"regional_hours": 72', '"regional_hours": 73'),
    ('configs/environment.yaml', '"hot_region_gain": 1.65', '"hot_region_gain": 1.66'),
    ('configs/environment.yaml', '"initial": 3500', '"initial": 3501'),
])
def test_registered_parameter_drift_is_rejected_without_resealing(source_copy, relative, before, after):
    path = source_copy / relative
    original = path.read_text(encoding='utf-8')
    assert before in original
    path.write_text(original.replace(before, after), encoding='utf-8')
    registry_before = (source_copy / cfg.CONTRACT).read_bytes()
    with pytest.raises(ValueError, match='Registered source changed'):
        cfg.validate_configuration(source_copy)
    assert (source_copy / cfg.CONTRACT).read_bytes() == registry_before


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'bad_sha'])
def test_registry_cannot_omit_or_redirect_a_consumer(source_copy, mutation):
    path = source_copy / cfg.CONTRACT
    record = json.loads(path.read_text())
    name = cfg.SOURCE_FILES[0]
    if mutation == 'missing':
        del record['files'][name]
    elif mutation == 'extra':
        record['files']['../outside'] = record['files'][name]
    else:
        record['files'][name]['sha256'] = 'not-a-sha'
    path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='verification failed'):
        cfg.validate_configuration(source_copy)


def test_missing_contract_never_auto_generates_one(source_copy):
    path = source_copy / cfg.CONTRACT
    path.unlink()
    with pytest.raises(ValueError, match='verification failed'):
        cfg.validate_configuration(source_copy)
    assert not path.exists()


def test_intact_synthetic_build_receipt_can_be_hashed_without_loading(fake_build):
    receipt = cfg.validate_binary(fake_build)
    assert set(receipt['compiled_sources']) == set(cfg.CPP_SOURCES)
    assert len(receipt['artifacts']) == 2


@pytest.mark.parametrize('change', ['status', 'compiler', 'source', 'artifact', 'missing_manifest', 'extra_artifact', 'missing_mode', 'blas_missing', 'scalar_with_blas'])
def test_partial_or_stale_native_build_is_rejected(fake_build, change):
    path = fake_build / 'build_manifest.json'
    record = json.loads(path.read_text())
    if change == 'missing_manifest':
        path.unlink()
    elif change == 'artifact':
        (fake_build / next(iter(record['artifacts']))).write_bytes(b'corrupted')
    else:
        if change == 'status':
            record['status'] = 'BUILDING'
        elif change == 'compiler':
            record['compiler_version_returncode'] = 1
        elif change == 'source':
            record['sources']['scenario.hpp'] = '0' * 64
        elif change == 'extra_artifact':
            record['artifacts']['../other.dll'] = '0' * 64
        elif change == 'missing_mode':
            del record['scalar_inference']
        elif change == 'blas_missing':
            record['scalar_inference'] = False
        else:
            record['optional_blas_library'] = 'contradictory'
        path.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises((ValueError, FileNotFoundError)):
        cfg.validate_binary(fake_build)


def test_blas_receipt_requires_the_recorded_dependency_bytes(fake_build):
    library = fake_build / 'synthetic_blas_dependency.so'
    library.write_bytes(b'unit-test dependency; not loaded')
    path = fake_build / 'build_manifest.json'
    record = json.loads(path.read_text())
    record.update(scalar_inference=False, optional_blas_library=str(library.resolve()),
                  optional_blas_sha256=cfg.digest(library))
    path.write_text(json.dumps(record), encoding='utf-8')
    assert cfg.validate_binary(fake_build)['optional_blas']['sha256'] == cfg.digest(library)
    library.write_bytes(b'changed')
    with pytest.raises(ValueError, match='BLAS dependency changed'):
        cfg.validate_binary(fake_build)


def test_runtime_gate_checks_configuration_before_binary(source_copy, fake_build):
    path = source_copy / 'configs/environment.yaml'
    path.write_text(path.read_text().replace('"initial": 3500', '"initial": 3501'), encoding='utf-8')
    with pytest.raises(ValueError, match='configuration verification failed'):
        cfg.validate_runtime(fake_build, source_copy)
