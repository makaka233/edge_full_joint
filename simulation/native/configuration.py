"""Static checks for the reviewed YAML inputs, learning code and C++ tables.

This module works without third-party dependencies or an installed simulator.
The integrity manifest checks source identity and never supplies parameter values.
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


from simulation.native.paths import PROJECT

ROOT = PROJECT
CONTRACT = "simulation/native/contract.json"
SOURCE_FILES = (
    "agents/__init__.py",
    "agents/deployment/__init__.py",
    "agents/deployment/policy.py",
    "agents/scheduling/__init__.py",
    "agents/scheduling/policy.py",
    "agents/scheduling/replay.py",
    "agents/timing/__init__.py",
    "agents/timing/policy.py",
    "configs/environment.yaml",
    "configs/services.yaml",
    "configs/training.yaml",
    "configs/city.yaml",
    "configs/city_demand.yaml",
    "configs/city_regional.yaml",
    "simulation/city_budget.py",
    "simulation/city_bound.py",
    "simulation/city_layouts.py",
    "simulation/city_check.py",
    "simulation/city_plot.py",
    "simulation/__init__.py",
    "simulation/demand.py",
    "simulation/environment.py",
    "simulation/native/__init__.py",
    "simulation/native/build.py",
    "simulation/native/configuration.py",
    "simulation/native/inputs.py",
    "simulation/native/native_api.cpp",
    "simulation/native/native_exact.cpp",
    "simulation/native/paths.py",
    "simulation/native/preflight.py",
    "simulation/native/scenario.hpp",
    "simulation/reward.py",
    "simulation/topology.py",
    "training/__init__.py",
    "training/checkpoint.py",
    "training/evaluation.py",
    "training/trainer.py",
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
        _require(registry.get('schema') == 'native7200-config-contract-v2', 'Unsupported configuration registry')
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

    def environment():
        return json.loads(source["configs/environment.yaml"])

    def service_data():
        return json.loads(source["configs/services.yaml"])

    def training():
        return json.loads(source["configs/training.yaml"])

    def physical():
        env, svc = environment(), service_data()
        return dict(cpu=env['cpu'], edges=env['edges'], work=svc['work'],
                    input=svc['input'], services=svc['services'])

    def header(name):
        return _cpp_array(source["simulation/native/scenario.hpp"], name)

    for key, cpp_name, size, unit in (("cpu", "CPU", 32, "CU/s"),
                                     ("work", "WORK", 28, "CU"),
                                     ("input", "INPUT", 28, "Mbit")):
        def arrays(key=key, cpp_name=cpp_name, size=size, unit=unit):
            a, b = physical()[key], header(cpp_name)
            _require(len(a) == len(b) == size, "Wrong array length")
            _require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in a), "Invalid source values")
            _require(a == b, "YAML and compiled-source doubles differ")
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
        times = header("PATH_TIME")
        _require(bandwidth == environment()['directed_bandwidth_mbps'], 'C++ and YAML link bandwidth differ')
        _require(len(bandwidth) == 104 and all(v in (200, 300, 500) for v in bandwidth), "Directed bandwidth table changed")
        _require(len(paths) == len(lengths) == 32, "Route matrix dimensions changed")
        for u in range(32):
            _require(len(paths[u]) == len(lengths[u]) == 32, "Route row dimensions changed")
            for v in range(32):
                n = lengths[u][v]
                _require(type(n) is int and 0 <= n <= 6 and len(paths[u][v]) == 6, "Invalid route length")
                current = u
                cost = 0.
                for link in paths[u][v][:n]:
                    _require(type(link) is int and 0 <= link < 104, "Invalid route link")
                    a, b = directed[link]
                    _require(a == current, "C++ route does not follow configured topology")
                    current = b
                    cost += 1. / bandwidth[link]
                _require(current == v and all(x == -1 for x in paths[u][v][n:]), "Wrong route endpoint/padding")
                _require(abs(cost - times[u][v]) < 1.e-14, "Wrong compiled path time")
        return {"undirected_edges": 52, "directed_resources": 104,
                "checked": "every route follows the configured edge order and reaches its endpoint",
                "not_checked": "independent shortest-path optimality"}
    check("route_topology", routes)

    def outputs():
        tree = ast.parse(source["simulation/topology.py"])
        targets = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                           and t.value.id == "OUT" for t in n.targets)]
        expression = "INPUT[c[i+1]] if i<len(c)-1 else TERMINAL_BYTES[ss]*8e-6"
        _require(len(targets) == 1 and _same_expression(targets[0], ast.parse(expression, mode="eval").body), "Python OUTPUT formula changed; review audit derivation")
        p = physical()
        derived = [None] * 28
        terminals = service_data()['terminal_output_bytes']
        _require(len(terminals) == 10, 'Need one final output size per service')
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
        long = environment()['long_demand']
        h = long['macro_seconds']
        demand = ast.parse(source["simulation/demand.py"])
        _require(any(isinstance(node, ast.Assign) and ast.unparse(node) == "H = float(LONG['macro_seconds'])"
                     for node in demand.body), 'Demand generator must read configured GS duration')
        _require(h == 7200, "Python/config macro duration mismatch")
        engine = source["simulation/native/native_exact.cpp"]
        divisors = re.findall(r"int\s+p\s*=\s*int\(r\.at\s*/\s*([\d.]+)\)", engine)
        _require(len(divisors) == 3 and all(float(x) == 7200 for x in divisors), "Native arrival-period accounting changed")
        deadline = re.findall(r"constexpr\s+double\s+DEADLINE\s*=\s*([\d.]+)\s*;", engine)
        _require(len(deadline) == 1 and float(deadline[0]) == environment()["deadline_seconds"] == 1.5, "Native deadline changed")
        end = ast.parse("steps*H", mode="eval").body
        tail = [n.right.value for n in ast.walk(ast.parse(source["training/trainer.py"]))
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)
                and _same_expression(n.left, end) and isinstance(n.right, ast.Constant)]
        _require(len(tail) == 3 and tail == [environment()["scoring_tail_seconds"]] * 3 == [1.50001] * 3, "Arrival/advance tail durations changed")
        return {"macro_seconds": h, "deadline_seconds": 1.5, "tail_seconds": 1.50001,
                "legacy_micro_seconds": long["micro_seconds"], "micro_seconds_used_for_native_duration": False}
    check("physical_time_sources", times)

    def wireless():
        caps = re.findall(r"for\(int i=0;i<32;i\+\+\)resources\[136\+i\]\.cap=([\d.]+);",
                          source["simulation/native/native_exact.cpp"])
        _require(len(caps) == 1 and float(caps[0]) == environment()["ap_mbps"] == 300, "Native AP capacity declaration changed")
        return {"access_points": 32, "capacity_per_ap_Mbps": 300,
                "note": "Current candidate value; not the historical EXP115 AP table."}
    check("wireless_source", wireless)

    def unused_metadata():
        tree = ast.parse(source["simulation/demand.py"])
        used = sorted({n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript)
                       and isinstance(n.value, ast.Name) and n.value.id == "LONG"
                       and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)})
        config = environment()['long_demand']
        inactive = sorted(set(config) - set(used))
        _require(inactive == ["decoder", "micro_seconds", "rate_matching", "version"], "Demand metadata usage changed")
        return {"consumer": "simulation/demand.py", "read_keys": used,
                "keys_not_read_by_consumer": inactive,
                "scope": "Direct LONG[...] reads in this module, not an executable configuration replacement."}
    check("demand_metadata_usage", unused_metadata)

    def storage_and_costs():
        tree = ast.parse(source['simulation/reward.py'])
        values = {}
        for name, length in (('RAM_STAGE', 28), ('SSD_STAGE', 28), ('RAM_NODE', 32), ('SSD_NODE', 32)):
            table = environment() if name.endswith('_NODE') else service_data()
            array = table[name.lower()]
            _require(len(array) == length and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in array), f'Invalid {name}')
            values[name] = array
        weights = training()['reward']
        _require(weights == dict(holding_weight=.08, switch_weight=.04, removal_ratio=.25,
                                 delay_weight=10, timeout_penalty_seconds=11.5), 'Frozen reward weights changed')
        formulas = {
            'legal': 'X.shape==(28,32) and X.any(axis=1).all() and (X.T@RAM_STAGE<=RAM_NODE+1e-6).all() and (X.T@SSD_STAGE<=SSD_NODE+1e-5).all()',
            'footprint': '2/32*np.sum((X.T@RAM_STAGE)/RAM_NODE+(X.T@SSD_STAGE)/SSD_NODE)',
            'switch_cost': "WEIGHTS['switch_weight']*(footprint((~before)&after)+WEIGHTS['removal_ratio']*footprint(before&(~after)))",
            'holding_cost': "WEIGHTS['holding_weight']*footprint(X)",
            'system_reward': "-(WEIGHTS['delay_weight']*mean_penalized_s+holding+switch)",
        }
        for name, expression in formulas.items():
            _require(_same_expression(_return_expression(tree, name), ast.parse(expression, mode='eval').body), f'Frozen {name} expression changed')
        reward_tree = ast.parse(source['training/trainer.py'])
        scores = [n.value for n in ast.walk(reward_tree) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'score' for t in n.targets)]
        expected = "system_reward(cohort['mean_penalized_s'],holding_cost(deployment['layout']),switch_cost(deployment['old'],deployment['layout']))"
        _require(len(scores) == 1 and _same_expression(scores[0], ast.parse(expected, mode='eval').body), 'Original training Reward expression changed')
        evaluation = ast.parse(source['training/evaluation.py'])
        frozen_scores = [n.value for n in ast.walk(evaluation) if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == 'reward' for t in n.targets)]
        frozen_expression = "system_reward(score['mean_penalized_s'],holding_cost(x))"
        _require(len(frozen_scores) == 1 and _same_expression(frozen_scores[0], ast.parse(frozen_expression, mode='eval').body), 'Frozen fixed-layout evaluation Reward changed')
        penalty = re.findall(r'periods\[p\]\.delay_sum\s*\+=\s*([\d.]+);', source['simulation/native/native_exact.cpp'])
        _require(penalty == ['11.5'], 'Original timeout penalty changed')
        effective['storage'] = dict(values=values, unit='GiB', precision='Original six-decimal transcription retained')
        effective['costs_and_reward'] = dict(
            footprint_resource_normalizer=2, node_normalizer=32,
            **weights,
            legal_ram_tolerance=1e-6, legal_ssd_tolerance=1e-5,
            expressions=formulas, training_reward_expression=expected,
            frozen_fixed_layout_reward_expression=frozen_expression,
            costs_unit='dimensionless normalized resource cost per macro period',
        )
        return dict(storage_unit='GiB', fixed_formula_AST_equal=True, timeout_penalty_seconds=11.5)
    check('storage_cost_and_reward', storage_and_costs)

    def demand_parameters():
        env = environment()
        preferences = env['regional_service_preference_weights']
        phase = env['phase_radians']
        params = env['regime_and_clipping']
        effective['training_defaults'] = training()
        effective['configured_environment'] = env
        effective['configured_services'] = service_data()
        effective['demand'] = dict(
            lifecycle=env['lifecycle'], long_demand=env['long_demand'],
            H_seconds=env['long_demand']['macro_seconds'], DAY_seconds=env['day_seconds'],
            regional_service_preference_weights=preferences,
            preference_normalization='Each row divided by its row sum, retaining original numpy order',
            phase_radians=phase, regime_and_clipping=params,
            initial_rng_streams=['stable_seed(seed, centers)', 'stable_seed(seed, residuals)', 'stable_seed(seed, initial)'],
            source_literals={name: _numeric_source_values(source[name]) for name in (
                'simulation/demand.py',)},
        )
        effective['physical'] = physical()
        effective['compiled_tables'] = {name: header(name) for name in (
            'CPU', 'WORK', 'INPUT', 'OUTPUT', 'BANDWIDTH', 'START', 'LEN', 'STAGES', 'ROUTE_L', 'ROUTE', 'PATH_TIME', 'A_HOSTS', 'B_HOSTS')}
        effective['native_time_and_wireless'] = dict(macro_seconds=7200, deadline_seconds=1.5,
                                                    scoring_tail_seconds=1.50001, AP_Mbps=[300.]*32)
        controls = {}
        for name in ('trainer.py', 'checkpoint.py', 'evaluation.py'):
            key = 'training/' + name
            controls[key] = [dict(options=[ast.literal_eval(x) for x in n.args if isinstance(x, ast.Constant)],
                                  arguments={k.arg: ast.unparse(k.value) for k in n.keywords})
                             for n in ast.walk(ast.parse(source[key])) if isinstance(n, ast.Call)
                             and isinstance(n.func, ast.Attribute) and n.func.attr == 'add_argument']
        effective['runtime_CLI_controls'] = controls
        effective['runtime_CLI_scope'] = 'Defaults and expressions only. Actual run arguments remain explicit in the run identity/checkpoint; this audit does not choose seeds, horizons or diagnostic rate.'
        return dict(all_YAML_fields_exported=True, demand_literals_exported=True,
                    CLI_defaults_exported=True, no_module_execution=True)
    check('effective_parameter_export', demand_parameters)

    def city_parameters():
        city = json.loads(source['configs/city.yaml'])
        demand = json.loads(source['configs/city_demand.yaml'])
        def positive(xs, n):
            return len(xs) == n and all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in xs)
        _require(len(city['node_types']) == 32 and len(city['regions']) == 4, 'Invalid city geometry')
        _require(positive(city['jitter'], 3) and max(city['jitter']) < 1, 'Invalid capacity range')
        nodes = [city['tiers'][key] for key in city['node_types']]
        _require(all(positive(n, 3) for n in nodes), 'Invalid tier capacity')
        svc = city['services']
        fair = city['fair']
        _require(fair['relative_activity'] > 0 and fair['tensor_header_bytes'] == 32,
                 'Invalid city activity ratio or message header')
        for kind, roles in fair['preferred_services'].items():
            _require(set(roles) == {k for k in demand[kind] if k.endswith('_mix')},
                     'Role prior must replace every calibrated mix')
            for ids in roles.values():
                _require(set(ids) <= set(demand[kind]['services']), 'Unknown preferred service')
        _require(set(fair['preferred_services']) == {'mobile', 'fixed'}, 'Missing city user group')
        shapes = fair['dense_fp16_by_receiving_stage']
        _require(set(shapes) == {str(k) for chain in service_data()['services'] for k in chain[1:]},
                 'Dense tensors must address exactly the interstage inputs')
        _require(all(shape and all(type(n) is int and n>0 for n in shape) for shape in shapes.values()),
                 'Invalid city tensor dimensions')
        _require(set(svc) == {'work','input','ram_stage','ssd_stage','terminal_output_bytes'}, 'Unexpected service overlay')
        for name, arr in svc.items():
            _require(positive(arr, 10 if name == 'terminal_output_bytes' else 28), 'Invalid city ' + name)
        for chain in service_data()['services']:
            sizes = [sum(svc[key][i] for i in chain) for key in ('ram_stage', 'ssd_stage')]
            _require(any(all(row[i+1]*(1-city['jitter'][i+1]) >= sizes[i] for i in range(2))
                         for row in nodes), 'Whole chain has no guaranteed host')
        _require(demand['history_lags_gs'] == [0, 1, 3, 6] and positive([demand['nominal_rps']], 1),
                 'City history or reference load drift')
        _require(0 < demand['knot_seconds'] < 7200 and 7200 % demand['knot_seconds'] == 0,
                 'A city decision must coincide with a demand knot to prevent lookahead')
        for kind in ('mobile', 'fixed'):
            origin = demand[kind]
            for name, probabilities in origin.items():
                if name.endswith('_mix'):
                    _require(positive(probabilities, len(origin['services'])) and
                             abs(sum(probabilities)-1) < 1e-10, 'Invalid service distribution')
        effective['city'] = dict(profile=city, demand=demand, route_table='same as baseline',
                                 physical_tables='validated and read back per instance in city-check')
        return dict(profile=city['profile'], tiers=len(city['tiers']), history_only=True)
    check('city_overlay', city_parameters)

    def regional_parameters():
        cfg = json.loads(source['configs/city_regional.yaml'])
        demand = json.loads(source['configs/city_demand.yaml'])
        city = json.loads(source['configs/city.yaml'])
        _require(cfg['region_nodes'] == list('CBEEBBEE'), 'Regional node order')
        _require(cfg['tensor_bytes_per_element'] == 1, 'Regional tensor format')
        project = cfg['multiday']
        _require(project['version'] != cfg['profile'], 'Distinct multiday version')
        lo, hi = project['duration_days']
        _require(type(lo) is int and type(hi) is int and 2 <= lo <= hi <= 5
                 and 0 < project['ramp_hours'] * 2 < lo * 24, 'Project lifetime')
        for key in ('gap_days','relative_activity'):
            low, high = project[key]
            _require(1 <= low <= high < float('inf'), 'Project ' + key)
        groups = project['projects_by_region']
        _require(len(groups) == 4 and all(groups)
                 and all(len(pair) == len(set(pair)) == 2 and set(pair) <= set(range(10))
                         for group in groups for pair in group), 'Regional project services')
        for kind in ('mobile','fixed'):
            roles = cfg['preferred_services'][kind]
            _require(set(roles) == set(city['fair']['preferred_services'][kind]) and
                     all(set(ids) <= set(demand[kind]['services']) for ids in roles.values()), 'Regional roles')
        _require(len(cfg['fixed_fraction']) == len(demand['clock_hours'])
                 and len(cfg['out_probability']) == 2
                 and all(0 < x < 1 for x in cfg['fixed_fraction'] + cfg['out_probability']), 'Regional activity')
        cap = cfg['service_mbps']
        for i,(a,b,_) in enumerate(environment()['edges']):
            rate = cap['local' if a//8 == b//8 else 'interregion']
            _require(0 < rate <= min(environment()['directed_bandwidth_mbps'][2*i:2*i+2]), 'Regional rate')
        resources = [cfg['tiers'][t] for t in cfg['region_nodes']]
        for i,k in enumerate(('ram_stage','ssd_stage'),1):
            sizes = city['services'][k]
            _require(min(t[i] for t in resources) > 0, 'Regional storage')
            _require(max(t[i] for t in resources)*(1-city['jitter'][i]) >=
                     max(sum(sizes[z] for z in chain) for chain in service_data()['services']),
                     'Regional whole-chain support')
        return dict(profile=cfg['profile'], directed_service_mbps=cap, fixed_routes=True)
    check('regional_overlay', regional_parameters)

    if build_dir is not None:
        check('compiled_binary_identity', lambda: validate_binary(build_dir, project=root))

    return {
        "schema": "native-7200s-config-audit-v2",
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "scope": "Static source/configuration consistency only; no native load, no simulation, no physical acceptance.",
        "source_root": str(root), "source_sha256": manifest, "checks": checks,
        "effective_configuration": effective,
        "sources": [
            {"field": "CPU / work / input", "runtime": "simulation/native/scenario.hpp", "observation": "configs/environment.yaml and configs/services.yaml via simulation/topology.py", "units": ["CU/s", "CU", "Mbit"]},
            {"field": "RAM / SSD / deployment costs", "runtime": "configs/{environment,services,training}.yaml via simulation/reward.py", "units": "table resource units; normalized footprint cost", "precision": "Existing six-decimal storage transcription; not replaced with historical higher-precision data."},
            {"field": "UserPlan / reference rate / forecasts", "runtime": "configs/environment.yaml via simulation/demand.py", "units": "users, requests/s, macro periods"},
            {"field": "long demand", "runtime": "configs/environment.yaml via simulation/demand.py", "units": "macro seconds; residence hours; dimensionless AR/probabilities"},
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
        _require(sources.get(name) == digest(project / 'simulation/native' / name), f'Native build source mismatch: {name}')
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
