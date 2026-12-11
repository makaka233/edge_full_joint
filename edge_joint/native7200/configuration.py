"""The single configuration authority registry and fail-closed runtime checks.

Values remain in their original lossless JSON/C++/Python representations. The
reviewed registry names every active input and consumer; it is never generated
or repaired at runtime. This module uses only the standard library and never
loads a simulator, advances physical time, or edits configuration/checkpoints.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re


from edge_joint.native7200.paths import PROJECT

ROOT = PROJECT
CONTRACT = "configs/native7200/contract.json"
SOURCE_FILES = (
    "configs/native7200/physical_inputs.json", "edge_joint/native7200/native/scenario.hpp",
    "edge_joint/native7200/formal_observation.py", "edge_joint/native7200/formal_demand.py",
    "edge_joint/native7200/formal_userplan.py", "edge_joint/native7200/run_formal.py",
    "edge_joint/native7200/native/native_exact.cpp", "edge_joint/native7200/deployment_resources.py",
    "configs/native7200/exp086_long_demand.json", "configs/native7200/exp112_lifecycle.json",
    "edge_joint/native7200/native/native_api.cpp",
    "edge_joint/native7200/training_records.py",
    "edge_joint/native7200/training_checkpoint.py",
    "edge_joint/native7200/evaluate_formal.py",
    "edge_joint/native7200/native_bridge.py",
    "edge_joint/native7200/native_paths.py",
    "edge_joint/native7200/paths.py",
    "edge_joint/native7200/configuration.py",
    "edge_joint/native7200/build_native.py",
    "edge_joint/native7200/restartable_train.py",
    "edge_joint/native7200/timing.py",
    "edge_joint/native7200/runtime_identity.py",
    "edge_d/native7200.py",
    "edge_s/native7200.py",
    "edge_d/__init__.py",
    "edge_s/__init__.py",
    "edge_joint/__init__.py",
    "edge_joint/native7200/__init__.py",
)
FILES = (*SOURCE_FILES, CONTRACT)
CPP_SOURCES = ("native_api.cpp", "native_exact.cpp", "scenario.hpp")


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _return_expression(tree, function):
    definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    returns = [n.value for n in definition.body if isinstance(n, ast.Return)]
    _require(len(returns) == 1, f'Expected one top-level return: {function}')
    return returns[0]


def _literal_array(tree, name):
    assignment = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    _require(isinstance(assignment, ast.Call) and bool(assignment.args), f'No array literal: {name}')
    return ast.literal_eval(assignment.args[0])


def _literal_dict(tree, name):
    assignment = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    _require(isinstance(assignment, ast.Call) and isinstance(assignment.func, ast.Name)
             and assignment.func.id == 'dict', f'No named parameter literal: {name}')
    return {k.arg: ast.literal_eval(k.value) for k in assignment.keywords}


def _numeric_source_values(text):
    """Export source-literal context without evaluating/importing the module."""
    lines = text.splitlines()
    seen, result = set(), []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            key = (node.lineno, node.value)
            if key not in seen:
                seen.add(key)
                result.append(dict(line=node.lineno, value=node.value,
                                   source_expression=lines[node.lineno-1].strip()))
    return sorted(result, key=lambda item: item['line'])


def _cpp_array(text, name):
    match = re.search(r"constexpr\s+(?:double|int|int16_t|uint8_t)\s+" +
                      re.escape(name) + r"((?:\[\d+\])+)\s*=\s*(\{.*?\});",
                      text, re.DOTALL)
    if match is None:
        raise ValueError(f"Missing supported C++ declaration: {name}")
    shape = [int(n) for n in re.findall(r"\d+", match[1])]
    values = ast.literal_eval(match[2].replace("{", "[").replace("}", "]"))

    def check(value, dims):
        if dims:
            if not isinstance(value, list) or len(value) != dims[0]:
                raise ValueError(f"Incorrect dimensions: {name}")
            for item in value:
                check(item, dims[1:])
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid numerical value: {name}")

    check(values, shape)
    return values


def _assignment(tree, name):
    matches = [n.value for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    if len(matches) != 1:
        raise ValueError(f"Expected one top-level assignment: {name}")
    return ast.literal_eval(matches[0])


def _same_expression(left, right):
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root=ROOT, build_dir=None):
    """Return a JSON-serializable report, including FAIL for unreadable sources."""
    root = Path(root).resolve()
    checks = []
    source = {}
    manifest = {}
    effective = {}

    def check(name, callback):
        try:
            details = callback()
            checks.append({"name": name, "status": "PASS", "details": details})
        except (AssertionError, KeyError, ValueError, TypeError, IndexError,
                SyntaxError, AttributeError, StopIteration, OSError) as exc:
            checks.append({"name": name, "status": "FAIL", "error": str(exc) or type(exc).__name__})

    for name in FILES:
        try:
            data = (root / name).read_bytes()
            source[name] = data.decode("utf-8")
            manifest[name] = hashlib.sha256(data).hexdigest()
        except (OSError, UnicodeError) as exc:
            checks.append({"name": "read:" + name, "status": "FAIL", "error": str(exc)})

    def authorities():
        registry = json.loads(source[CONTRACT])
        _require(registry.get('schema') == 'native7200-config-contract-v1', 'Unsupported configuration registry')
        entries = registry['files']
        _require(set(entries) == set(SOURCE_FILES), 'Authority registry has missing or unexpected source entries')
        for path in SOURCE_FILES:
            expected = entries[path]['sha256']
            _require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), f'Invalid SHA256: {path}')
            _require(manifest[path] == expected, f'Registered source changed: {path}')
        effective['authority_registry'] = registry['authorities']
        effective['metrics'] = registry['metrics']
        return dict(files=len(entries), registry_sha256=manifest[CONTRACT],
                    policy='No auto-seal or silent repair; change the reviewed contract explicitly')
    check('authority_registry', authorities)

    def physical():
        return json.loads(source["configs/native7200/physical_inputs.json"])

    def header(name):
        return _cpp_array(source["edge_joint/native7200/native/scenario.hpp"], name)

    for key, cpp_name, size, unit in (("cpu", "CPU", 32, "CU/s"),
                                     ("work", "WORK", 28, "CU"),
                                     ("input", "INPUT", 28, "Mbit")):
        def arrays(key=key, cpp_name=cpp_name, size=size, unit=unit):
            a, b = physical()[key], header(cpp_name)
            _require(len(a) == len(b) == size, "Wrong array length")
            _require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in a), "Invalid source values")
            _require(a == b, "JSON and compiled-source doubles differ")
            return {"count": size, "comparison": "exact parsed double equality", "unit": unit}
        check("physical_" + key, arrays)

    def services():
        rows = physical()["services"]
        _require(len(rows) == 10 and [x for row in rows for x in row] == list(range(28)), "Service coverage/order changed")
        starts, lengths, stages = header("START"), header("LEN"), header("STAGES")
        _require([stages[s:s+n] for s, n in zip(starts, lengths)] == rows, "C++ service stages differ")
        _require(len(starts) == len(lengths) == 10 and len(stages) == 28, "C++ service dimensions changed")
        return {"services": 10, "stages": 28}
    check("service_mapping", services)

    def routes():
        edges = physical()["edges"]
        _require(len(edges) == 52, "Physical edge count changed")
        directed = []
        for u, v, weight in edges:
            _require(type(u) is int and type(v) is int and 0 <= u < 32 and 0 <= v < 32 and u != v, "Invalid endpoints")
            _require(weight == 1, "Topology edge weights changed")
            directed.extend(((u, v), (v, u)))
        _require(len(set(directed)) == 104, "Duplicated links")
        paths, lengths, bandwidth = header("ROUTE"), header("ROUTE_L"), header("BANDWIDTH")
        _require(len(bandwidth) == 104 and all(v in (200, 300, 500) for v in bandwidth), "Directed bandwidth table changed")
        _require(len(paths) == len(lengths) == 32, "Route matrix dimensions changed")
        for u in range(32):
            _require(len(paths[u]) == len(lengths[u]) == 32, "Route row dimensions changed")
            for v in range(32):
                n = lengths[u][v]
                _require(type(n) is int and 0 <= n <= 6 and len(paths[u][v]) == 6, "Invalid route length")
                current = u
                for link in paths[u][v][:n]:
                    _require(type(link) is int and 0 <= link < 104, "Invalid route link")
                    a, b = directed[link]
                    _require(a == current, "C++ route does not follow JSON topology")
                    current = b
                _require(current == v and all(x == -1 for x in paths[u][v][n:]), "Wrong route endpoint/padding")
        return {"undirected_edges": 52, "directed_resources": 104,
                "checked": "every route follows the JSON edge order and reaches its endpoint",
                "not_checked": "independent shortest-path optimality or PATH_TIME rounding"}
    check("route_topology", routes)

    def outputs():
        tree = ast.parse(source["edge_joint/native7200/formal_observation.py"])
        targets = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                           and t.value.id == "OUT" for t in n.targets)]
        expression = "INPUT[c[i+1]] if i<len(c)-1 else [512,512,160,112,224,112,2336,80,160,64][ss]*8e-6"
        _require(len(targets) == 1 and _same_expression(targets[0], ast.parse(expression, mode="eval").body), "Python OUTPUT formula changed; review audit derivation")
        p = physical()
        derived = [None] * 28
        terminals = [512, 512, 160, 112, 224, 112, 2336, 80, 160, 64]
        for ss, row in enumerate(p["services"]):
            for i, stage in enumerate(row):
                derived[stage] = p["input"][row[i+1]] if i < len(row)-1 else terminals[ss]*8e-6
        compiled = header("OUTPUT")
        _require(len(compiled) == 28, "C++ OUTPUT dimensions changed")
        differences = {str(i): (float(a)-float(b)).hex() for i, (a, b) in enumerate(zip(compiled, derived)) if a != b}
        expected = {"8": "0x1.0000000000000p-62", "23": "0x1.0000000000000p-63", "25": "0x1.0000000000000p-62"}
        _require(differences == expected, "OUTPUT no longer has the exact recorded rounding differences")
        return {"unit": "Mbit", "comparison": "exact differences; no tolerance", "cpp_minus_python_hex": differences,
                "note": "Preserve both original representations; do not regenerate either table."}
    check("output_known_rounding", outputs)

    def times():
        long = json.loads(source["configs/native7200/exp086_long_demand.json"])
        h = _assignment(ast.parse(source["edge_joint/native7200/formal_demand.py"]), "H")
        _require(h == long["macro_seconds"] == 7200, "Python/config macro duration mismatch")
        engine = source["edge_joint/native7200/native/native_exact.cpp"]
        divisors = re.findall(r"int\s+p\s*=\s*int\(r\.at\s*/\s*([\d.]+)\)", engine)
        _require(len(divisors) == 3 and all(float(x) == 7200 for x in divisors), "Native arrival-period accounting changed")
        deadline = re.findall(r"constexpr\s+double\s+DEADLINE\s*=\s*([\d.]+)\s*;", engine)
        _require(len(deadline) == 1 and float(deadline[0]) == 1.5, "Native deadline changed")
        end = ast.parse("steps*H", mode="eval").body
        tail = [n.right.value for n in ast.walk(ast.parse(source["edge_joint/native7200/run_formal.py"]))
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)
                and _same_expression(n.left, end) and isinstance(n.right, ast.Constant)]
        _require(len(tail) == 3 and tail == [1.50001] * 3, "Arrival/advance tail durations changed")
        return {"macro_seconds": h, "deadline_seconds": 1.5, "tail_seconds": 1.50001,
                "legacy_micro_seconds": long["micro_seconds"], "micro_seconds_used_for_native_duration": False}
    check("physical_time_sources", times)

    def wireless():
        caps = re.findall(r"for\(int i=0;i<32;i\+\+\)resources\[136\+i\]\.cap=([\d.]+);",
                          source["edge_joint/native7200/native/native_exact.cpp"])
        _require(len(caps) == 1 and float(caps[0]) == 300, "Native AP capacity declaration changed")
        return {"access_points": 32, "capacity_per_ap_Mbps": 300,
                "note": "Current candidate value; not the historical EXP115 AP table."}
    check("wireless_source", wireless)

    def unused_metadata():
        tree = ast.parse(source["edge_joint/native7200/formal_demand.py"])
        used = sorted({n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript)
                       and isinstance(n.value, ast.Name) and n.value.id == "LONG"
                       and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)})
        config = json.loads(source["configs/native7200/exp086_long_demand.json"])
        inactive = sorted(set(config) - set(used))
        _require(inactive == ["decoder", "micro_seconds", "rate_matching", "version"], "Demand metadata usage changed")
        return {"consumer": "edge_joint/native7200/formal_demand.py", "read_keys": used,
                "keys_not_read_by_consumer": inactive,
                "scope": "Direct LONG[...] reads in this module, not an executable configuration replacement."}
    check("demand_metadata_usage", unused_metadata)

    def storage_and_costs():
        tree = ast.parse(source['edge_joint/native7200/deployment_resources.py'])
        values = {}
        for name, length in (('RAM_STAGE', 28), ('SSD_STAGE', 28), ('RAM_NODE', 32), ('SSD_NODE', 32)):
            array = _literal_array(tree, name)
            _require(len(array) == length and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in array), f'Invalid {name}')
            values[name] = array
        formulas = {
            'legal': 'X.shape==(28,32) and X.any(axis=1).all() and (X.T@RAM_STAGE<=RAM_NODE+1e-6).all() and (X.T@SSD_STAGE<=SSD_NODE+1e-5).all()',
            'footprint': '2/32*np.sum((X.T@RAM_STAGE)/RAM_NODE+(X.T@SSD_STAGE)/SSD_NODE)',
            'switch_cost': '.04*(footprint((~before)&after)+.25*footprint(before&(~after)))',
            'holding_cost': '.08*footprint(X)',
        }
        for name, expression in formulas.items():
            _require(_same_expression(_return_expression(tree, name), ast.parse(expression, mode='eval').body), f'Frozen {name} expression changed')
        reward_tree = ast.parse(source['edge_joint/native7200/training_records.py'])
        scores = [n.value for n in ast.walk(reward_tree) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'score' for t in n.targets)]
        expected = "-(10*cohort['mean_penalized_s']+holding_cost(deployment['layout'])+switch_cost(deployment['old'],deployment['layout']))"
        _require(len(scores) == 1 and _same_expression(scores[0], ast.parse(expected, mode='eval').body), 'Original training Reward expression changed')
        evaluation = ast.parse(source['edge_joint/native7200/evaluate_formal.py'])
        frozen_scores = [n.value for n in ast.walk(evaluation) if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == 'reward' for t in n.targets)]
        frozen_expression = "-(10*score['mean_penalized_s']+holding_cost(x))"
        _require(len(frozen_scores) == 1 and _same_expression(frozen_scores[0], ast.parse(frozen_expression, mode='eval').body), 'Frozen fixed-layout evaluation Reward changed')
        penalty = re.findall(r'periods\[p\]\.delay_sum\s*\+=\s*([\d.]+);', source['edge_joint/native7200/native/native_exact.cpp'])
        _require(penalty == ['11.5'], 'Original timeout penalty changed')
        effective['storage'] = dict(values=values, unit='GiB', precision='Original six-decimal transcription retained')
        effective['costs_and_reward'] = dict(
            footprint_resource_normalizer=2, node_normalizer=32,
            holding_weight=.08, switch_weight=.04, removal_ratio=.25,
            delay_weight=10, timeout_penalty_seconds=11.5,
            legal_ram_tolerance=1e-6, legal_ssd_tolerance=1e-5,
            expressions=formulas, training_reward_expression=expected,
            frozen_fixed_layout_reward_expression=frozen_expression,
            costs_unit='dimensionless normalized resource cost per macro period',
        )
        return dict(storage_unit='GiB', fixed_formula_AST_equal=True, timeout_penalty_seconds=11.5)
    check('storage_cost_and_reward', storage_and_costs)

    def demand_parameters():
        tree = ast.parse(source['edge_joint/native7200/formal_demand.py'])
        preferences = _literal_array(tree, 'PREF')
        phase = _literal_array(tree, 'PHASE')
        params = _literal_dict(tree, 'PARAMS')
        effective['demand'] = dict(
            lifecycle=json.loads(source['configs/native7200/exp112_lifecycle.json']),
            long_demand=json.loads(source['configs/native7200/exp086_long_demand.json']),
            H_seconds=_assignment(tree, 'H'), DAY_seconds=_assignment(tree, 'DAY'),
            regional_service_preference_weights=preferences,
            preference_normalization='Each row divided by its row sum, retaining original numpy order',
            phase_radians=phase, regime_and_clipping=params,
            initial_rng_streams=['stable_seed(seed, centers)', 'stable_seed(seed, residuals)', 'stable_seed(seed, initial)'],
            source_literals={name: _numeric_source_values(source[name]) for name in (
                'edge_joint/native7200/formal_demand.py', 'edge_joint/native7200/formal_userplan.py')},
        )
        effective['physical'] = physical()
        effective['compiled_tables'] = {name: header(name) for name in (
            'CPU', 'WORK', 'INPUT', 'OUTPUT', 'BANDWIDTH', 'START', 'LEN', 'STAGES', 'ROUTE_L', 'ROUTE', 'PATH_TIME', 'A_HOSTS', 'B_HOSTS')}
        effective['native_time_and_wireless'] = dict(macro_seconds=7200, deadline_seconds=1.5,
                                                    scoring_tail_seconds=1.50001, AP_Mbps=[300.]*32)
        controls = {}
        for name in ('run_formal.py', 'restartable_train.py', 'evaluate_formal.py'):
            key = 'edge_joint/native7200/' + name
            controls[key] = [dict(options=[ast.literal_eval(x) for x in n.args if isinstance(x, ast.Constant)],
                                  arguments={k.arg: ast.unparse(k.value) for k in n.keywords})
                             for n in ast.walk(ast.parse(source[key])) if isinstance(n, ast.Call)
                             and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument']
        effective['runtime_CLI_controls'] = controls
        effective['runtime_CLI_scope'] = 'Defaults and expressions only. Actual run arguments remain explicit in the run identity/checkpoint; this audit does not choose seeds, horizons or diagnostic rate.'
        return dict(all_JSON_fields_exported=True, hardcoded_demand_literals_exported=True,
                    CLI_defaults_exported=True, no_module_execution=True)
    check('effective_parameter_export', demand_parameters)

    if build_dir is not None:
        check('compiled_binary_identity', lambda: validate_binary(build_dir, project=root))

    return {
        "schema": "native-7200s-config-audit-v2",
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "scope": "Static source/configuration consistency only; no native load, no simulation, no physical acceptance.",
        "source_root": str(root), "source_sha256": manifest, "checks": checks,
        "effective_configuration": effective,
        "sources": [
            {"field": "CPU / work / input", "runtime": "edge_joint/native7200/native/scenario.hpp", "observation": "configs/native7200/physical_inputs.json via edge_joint/native7200/formal_observation.py", "units": ["CU/s", "CU", "Mbit"]},
            {"field": "RAM / SSD / deployment costs", "runtime": "edge_joint/native7200/deployment_resources.py", "units": "table resource units; normalized footprint cost", "precision": "Existing six-decimal storage transcription; not replaced with historical higher-precision data."},
            {"field": "UserPlan / reference rate / forecasts", "runtime": "configs/native7200/exp112_lifecycle.json via edge_joint/native7200/formal_userplan.py and edge_joint/native7200/formal_demand.py", "units": "users, requests/s, macro periods"},
            {"field": "long demand", "runtime": "configs/native7200/exp086_long_demand.json via edge_joint/native7200/formal_demand.py", "units": "macro seconds; residence hours; dimensionless AR/probabilities"},
        ],
        "limitations": ["Registered source identity and algebra checks do not prove physical model correctness or convergence.",
                        "Physical values preserve the current native candidate, not the historical EXP115 environment.",
                        "Compiled binary is checked only when build_dir is supplied; static PASS alone does not certify a DLL."],
    }


def validate_configuration(project=PROJECT):
    """Refuse execution when registered source/configuration has drifted."""
    report = audit(root=project)
    if report['status'] != 'PASS':
        failed = '; '.join(c['name'] + ': ' + c.get('error', '') for c in report['checks'] if c['status'] != 'PASS')
        raise ValueError('Native7200 configuration verification failed: ' + failed)
    return report


def validate_binary(build_dir, project=PROJECT):
    """Bind a successful native build receipt to current C++ and artifact bytes.

    Build verification is deliberately independent from historical Python
    wrapper paths: only the three compiled C++ inputs are compared. Python
    consumers are checked by the configuration registry and checkpoint source
    identity. A missing/stale/partial build is never accepted on file existence.
    """
    build_dir, project = Path(build_dir).resolve(), Path(project).resolve()
    manifest_path = build_dir / 'build_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    _require(manifest.get('status') == 'BUILT_AND_ZERO_ARRIVAL_CHECKED', 'Native build has no successful zero-arrival receipt')
    _require(manifest.get('compiler_version_returncode') == 0, 'Compiler identity check did not succeed')
    sources = manifest['sources']
    for name in CPP_SOURCES:
        _require(sources.get(name) == digest(project / 'edge_joint/native7200/native' / name), f'Native build source mismatch: {name}')
    scalar = manifest.get('scalar_inference')
    blas_path, blas_hash = manifest.get('optional_blas_library'), manifest.get('optional_blas_sha256')
    if scalar is True:
        _require(blas_path is None and blas_hash is None, 'Scalar build contains contradictory BLAS identity')
        blas = None
    elif scalar is False:
        _require(isinstance(blas_path, str) and bool(blas_path), 'BLAS build has no recorded dependency path')
        _require(isinstance(blas_hash, str) and re.fullmatch(r'[0-9a-f]{64}', blas_hash), 'BLAS build has no dependency SHA256')
        _require(Path(blas_path).is_absolute(), 'BLAS dependency path must be explicit and absolute')
        _require(digest(blas_path) == blas_hash, 'Native BLAS dependency changed')
        blas = dict(path=blas_path, sha256=blas_hash)
    else:
        raise ValueError('Native inference build mode is missing or invalid')
    names = ('fast_exact.dll', 'native_exact.exe') if os.name == 'nt' else ('libfast_exact.so', 'native_exact')
    artifacts = manifest['artifacts']
    _require(set(artifacts) == set(names), 'Build artifact set or operating system differs')
    observed = {}
    for name in names:
        observed[name] = digest(build_dir / name)
        _require(artifacts[name] == observed[name], f'Native build artifact changed: {name}')
    return dict(build_directory=str(build_dir), manifest_sha256=digest(manifest_path),
                compiled_sources={name: sources[name] for name in CPP_SOURCES},
                artifacts=observed, zero_arrival_receipt=True,
                scalar_inference=scalar, optional_blas=blas,
                scope='Source/artifact identity, not full physical acceptance')


def validate_runtime(build_dir, project=PROJECT):
    """The formal load gate; it has no bypass flag or implicit build/reseal."""
    report = validate_configuration(project)
    receipt = validate_binary(build_dir, project)
    return dict(configuration_registry_sha256=report['source_sha256'][CONTRACT],
                source_sha256=report['source_sha256'], native=receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new JSON report; existing files are never overwritten")
    parser.add_argument("--build-dir", type=Path, help="Also verify a successful native build against current C++ and artifact bytes")
    args = parser.parse_args(argv)
    report = audit(build_dir=args.build_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
