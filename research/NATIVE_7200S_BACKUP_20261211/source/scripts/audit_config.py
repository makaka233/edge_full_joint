"""Read-only source/configuration consistency audit; no simulator imports or GS.

This is an inventory of the current candidate, not a replacement configuration
and not physical acceptance. Parsing is intentionally limited to the existing
declarations: changed syntax fails closed and requires a reviewed audit update.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "physical_inputs.json", "accelerated/scenario.hpp",
    "accelerated/formal_observation.py", "accelerated/formal_demand.py",
    "accelerated/formal_userplan.py", "accelerated/run_formal.py",
    "accelerated/native_exact.cpp", "deployment_resources.py",
    "configs/exp086_long_demand.json", "configs/exp112_lifecycle.json",
)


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


def audit(root=ROOT):
    """Return a JSON-serializable report, including FAIL for unreadable sources."""
    root = Path(root).resolve()
    checks = []
    source = {}
    manifest = {}

    def check(name, callback):
        try:
            details = callback()
            checks.append({"name": name, "status": "PASS", "details": details})
        except (AssertionError, KeyError, ValueError, TypeError, IndexError,
                SyntaxError, AttributeError) as exc:
            checks.append({"name": name, "status": "FAIL", "error": str(exc) or type(exc).__name__})

    for name in FILES:
        try:
            data = (root / name).read_bytes()
            source[name] = data.decode("utf-8")
            manifest[name] = hashlib.sha256(data).hexdigest()
        except (OSError, UnicodeError) as exc:
            checks.append({"name": "read:" + name, "status": "FAIL", "error": str(exc)})

    def physical():
        return json.loads(source["physical_inputs.json"])

    def header(name):
        return _cpp_array(source["accelerated/scenario.hpp"], name)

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
        tree = ast.parse(source["accelerated/formal_observation.py"])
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
        long = json.loads(source["configs/exp086_long_demand.json"])
        h = _assignment(ast.parse(source["accelerated/formal_demand.py"]), "H")
        _require(h == long["macro_seconds"] == 7200, "Python/config macro duration mismatch")
        engine = source["accelerated/native_exact.cpp"]
        divisors = re.findall(r"int\s+p\s*=\s*int\(r\.at\s*/\s*([\d.]+)\)", engine)
        _require(len(divisors) == 3 and all(float(x) == 7200 for x in divisors), "Native arrival-period accounting changed")
        deadline = re.findall(r"constexpr\s+double\s+DEADLINE\s*=\s*([\d.]+)\s*;", engine)
        _require(len(deadline) == 1 and float(deadline[0]) == 1.5, "Native deadline changed")
        end = ast.parse("steps*H", mode="eval").body
        tail = [n.right.value for n in ast.walk(ast.parse(source["accelerated/run_formal.py"]))
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)
                and _same_expression(n.left, end) and isinstance(n.right, ast.Constant)]
        _require(len(tail) == 3 and tail == [1.50001] * 3, "Arrival/advance tail durations changed")
        return {"macro_seconds": h, "deadline_seconds": 1.5, "tail_seconds": 1.50001,
                "legacy_micro_seconds": long["micro_seconds"], "micro_seconds_used_for_native_duration": False}
    check("physical_time_sources", times)

    def wireless():
        caps = re.findall(r"for\(int i=0;i<32;i\+\+\)resources\[136\+i\]\.cap=([\d.]+);",
                          source["accelerated/native_exact.cpp"])
        _require(len(caps) == 1 and float(caps[0]) == 300, "Native AP capacity declaration changed")
        return {"access_points": 32, "capacity_per_ap_Mbps": 300,
                "note": "Current candidate value; not the historical EXP115 AP table."}
    check("wireless_source", wireless)

    def unused_metadata():
        tree = ast.parse(source["accelerated/formal_demand.py"])
        used = sorted({n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript)
                       and isinstance(n.value, ast.Name) and n.value.id == "LONG"
                       and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)})
        config = json.loads(source["configs/exp086_long_demand.json"])
        inactive = sorted(set(config) - set(used))
        _require(inactive == ["decoder", "micro_seconds", "rate_matching", "version"], "Demand metadata usage changed")
        return {"consumer": "accelerated/formal_demand.py", "read_keys": used,
                "keys_not_read_by_consumer": inactive,
                "scope": "Direct LONG[...] reads in this module, not an executable configuration replacement."}
    check("demand_metadata_usage", unused_metadata)

    return {
        "schema": "native-7200s-config-audit-v1",
        "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL",
        "scope": "Static source/configuration consistency only; no native load, no simulation, no physical acceptance.",
        "source_root": str(root), "source_sha256": manifest, "checks": checks,
        "sources": [
            {"field": "CPU / work / input", "runtime": "accelerated/scenario.hpp", "observation": "physical_inputs.json via accelerated/formal_observation.py", "units": ["CU/s", "CU", "Mbit"]},
            {"field": "RAM / SSD / deployment costs", "runtime": "deployment_resources.py", "units": "table resource units; normalized footprint cost", "precision": "Existing six-decimal storage transcription; not replaced with historical higher-precision data."},
            {"field": "UserPlan / reference rate / forecasts", "runtime": "configs/exp112_lifecycle.json via accelerated/formal_userplan.py and formal_demand.py", "units": "users, requests/s, macro periods"},
            {"field": "long demand", "runtime": "configs/exp086_long_demand.json via accelerated/formal_demand.py", "units": "macro seconds; residence hours; dimensionless AR/probabilities"},
        ],
        "limitations": ["RAM/SSD and fee formulas are inventoried, not independently re-proven here.",
                        "Cross-source agreement does not prove historical physical equivalence or correctness.",
                        "Source hashes identify this inspection; they do not certify an existing compiled binary."],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new JSON report; existing files are never overwritten")
    args = parser.parse_args(argv)
    report = audit()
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
