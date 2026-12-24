"""Audit recorded conditional count/position freedom, without policy or steps.

Only the catalog and a fresh environment's time-zero static RAM/SSD frame are
read from the registered native engine. No weights, actor, simulation step,
action search, alternative deployment evaluation or repair is performed.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.deployment.paired_distribution import PairGeometry, CATEGORY_BITS
from research.REBUILD163.analyze import RESULTS, jsonl, read_json, tag_fields, write_csv
from training.environment import CURRENT_ENGINE, Environment, load_library, read_catalog


def band(slot):
    return "early_0_3" if slot <= 3 else "middle_4_6" if slot <= 6 else "late_7_10" if slot <= 10 else "terminal_11"


def unpack(record):
    if record["shape"] != [22, 32]:
        raise ValueError("unexpected matrix shape")
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(record["packed"]), dtype=np.uint8))
    if len(bits) != 704:
        raise ValueError("unexpected packed matrix length")
    return bits.reshape(22, 32)


def geometry(matrix, pair, caps, need):
    other = matrix.copy()
    other[pair] = 0
    free = caps - other.T @ need
    if np.any(free < 0):
        raise ValueError("recorded other twenty rows exceed physical quotas")
    return PairGeometry(free, need[pair])


def count_cases(record, matrix, initial_cover, caps, need, specs, identity, index):
    pair, action = record["pair"], record["action"]
    if len(pair) != 2 or len(set(pair)) != 2 or not 0 <= action < 1024:
        raise ValueError("invalid count factor")
    chosen = np.array([action // 32 + 1, action % 32 + 1])
    current = geometry(matrix, pair, caps, need)
    mask = current.count_mask()
    support = np.argwhere(mask) + 1
    if not mask[tuple(chosen - 1)]:
        raise ValueError("recorded quantity outside exact physical support")
    if not math.isclose(record["uniform_logp"], -math.log(len(support)), abs_tol=1e-10):
        raise ValueError("recorded count support differs from exact reconstruction")
    cover_support = np.argwhere(geometry(initial_cover, pair, caps, need).count_mask()) + 1
    block_id = f'{identity["tag"]}:{identity["period"]}:{index}'
    block = dict(id=block_id, **identity, trace_index=index, block=record["slot"],
                 band=band(record["slot"]), pair=pair, chosen=chosen.tolist(),
                 matrix=record["matrix"], free_after_removing_pair=current.free.tolist(),
                 physical_class_counts=current.class_counts().tolist(),
                 feasible_count_pairs=int(mask.sum()),
                 joint_count_mask=dict(shape=[32, 32], packed=np.packbits(mask).tobytes().hex()),
                 preceding_extra_copies=int(matrix.sum()) - 22,
                 used_ram_fraction=float((matrix.T @ need)[:, 0].sum() / caps[:, 0].sum()),
                 used_ssd_fraction=float((matrix.T @ need)[:, 1].sum() / caps[:, 1].sum()))
    rows = []
    for axis, stage in enumerate(pair):
        partner = 1 - axis
        joint_values = np.unique(support[:, axis])
        fixed_values = np.unique(support[support[:, partner] == chosen[partner], axis])
        joint_max, fixed_max = int(joint_values.max()), int(fixed_values.max())
        initial_max = int(cover_support[:, axis].max())
        single = bool(chosen[axis] == 1)
        forced = joint_max == 1
        if not single:
            reason = "not_singleton"
        elif forced:
            reason = "fixed_other20_precount_forced"
        elif fixed_max == 1:
            reason = "joint_tradeoff_with_selected_partner_count"
        else:
            reason = "chose_one_with_partner_fixed_room"
        rows.append(dict(count_block_id=block_id, **identity, block=record["slot"],
            band=band(record["slot"]), stage=stage, service=int(specs[stage, 0]),
            stage_position=int(specs[stage, 1]), stage_ram=int(need[stage, 0]),
            stage_ssd=int(need[stage, 1]), partner_stage=pair[partner],
            chosen_count=int(chosen[axis]), chosen_partner_count=int(chosen[partner]),
            selected_pair_joint_min=int(joint_values.min()), selected_pair_joint_max=joint_max,
            selected_pair_joint_values=joint_values.tolist(),
            selected_partner_fixed_max=fixed_max, selected_partner_fixed_values=fixed_values.tolist(),
            initial_recorded_cover_pair_joint_max=initial_max,
            joint_max_change_from_recorded_cover=joint_max - initial_max,
            feasible_count_pairs=len(support), preceding_extra_copies=block["preceding_extra_copies"],
            used_ram_fraction=block["used_ram_fraction"], used_ssd_fraction=block["used_ssd_fraction"],
            is_singleton=single, pre_count_forced_singleton=single and forced,
            chosen_singleton_despite_joint_room=single and not forced,
            partner_tradeoff_singleton=single and not forced and fixed_max == 1,
            singleton_with_fixed_partner_room=single and fixed_max > 1,
            newly_forced_since_recorded_cover=forced and initial_max > 1,
            reason=reason))
    return block, rows


def position_case(record, matrix, caps, need, identity, index):
    pair, action = record["pair"], record["action"]
    geo = geometry(matrix, pair, caps, need)
    counts = np.asarray(record["counts"], dtype=np.int64)
    order = np.asarray(record["node_order"], dtype=np.int64)
    categories = np.asarray(action["categories"], dtype=np.int64)
    if (sorted(order.tolist()) != list(range(32)) or categories.shape != (32,)
            or action["counts"] != counts.tolist() or action["node_order"] != order.tolist()
            or not geo.feasible(counts)):
        raise ValueError("invalid recorded position path")
    if record["kind"] == "terminal_place" and not np.array_equal(matrix[pair].sum(1), counts):
        raise ValueError("terminal position record changed its fixed counts")
    remaining, output = counts.copy(), np.zeros((2, 32), dtype=np.uint8)
    legal_counts, masks, stage_free = [], [], [0, 0]
    uniform_logp = 0.
    for offset, (node, category) in enumerate(zip(order, categories)):
        legal = geo.category_mask(int(node), remaining, order[offset + 1:])
        if not 0 <= category < 4 or not legal[category]:
            raise ValueError("recorded position choice cannot be completed legally")
        alternatives = int(legal.sum())
        legal_counts.append(alternatives)
        masks.append(int(np.sum(legal * (1 << np.arange(4)))))
        uniform_logp -= math.log(alternatives)
        for axis in (0, 1):
            stage_free[axis] += len(np.unique(CATEGORY_BITS[legal, axis])) > 1
        output[:, node] = CATEGORY_BITS[category]
        remaining -= CATEGORY_BITS[category]
    if remaining.any() or not np.array_equal(output.sum(1), counts):
        raise ValueError("recorded position path did not reach exact counts")
    if not math.isclose(uniform_logp, record["uniform_logp"], abs_tol=1e-10):
        raise ValueError("recorded position uniform path probability differs")
    row = dict(position_id=f'{identity["tag"]}:{identity["period"]}:{index}', **identity,
        trace_index=index, kind=record["kind"], block=record["slot"], band=band(record["slot"]),
        pair=pair, counts=counts.tolist(), physical_class_counts=geo.class_counts().tolist(),
        free_tokens=sum(value > 1 for value in legal_counts),
        forced_tokens=sum(value == 1 for value in legal_counts),
        observed_path_stage_free_tokens=stage_free,
        unique_conditional_two_row_matrix=all(value == 1 for value in legal_counts),
        uniform_path_logp=uniform_logp, legal_category_counts=legal_counts,
        legal_category_bitmasks=masks, node_order=order.tolist(), categories=categories.tolist())
    return row, output


def summarize_counts(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for values, sample in sorted(grouped.items()):
        single = sum(row["is_singleton"] for row in sample)
        forced = sum(row["pre_count_forced_singleton"] for row in sample)
        output.append(dict(zip(keys, values), stage_cases=len(sample), singleton_cases=single,
            pre_count_forced_singleton_cases=forced,
            chosen_singleton_despite_joint_room_cases=sum(row["chosen_singleton_despite_joint_room"] for row in sample),
            partner_tradeoff_singleton_cases=sum(row["partner_tradeoff_singleton"] for row in sample),
            singleton_with_fixed_partner_room_cases=sum(row["singleton_with_fixed_partner_room"] for row in sample),
            newly_forced_since_recorded_cover_cases=sum(row["newly_forced_since_recorded_cover"] for row in sample),
            forced_share_of_singletons=forced / single if single else None,
            singleton_share=single / len(sample),
            chosen_count_mean=float(np.mean([row["chosen_count"] for row in sample])),
            joint_max_mean=float(np.mean([row["selected_pair_joint_max"] for row in sample])),
            fixed_partner_max_mean=float(np.mean([row["selected_partner_fixed_max"] for row in sample])),
            initial_cover_joint_max_mean=float(np.mean([row["initial_recorded_cover_pair_joint_max"] for row in sample])),
            preceding_extra_copies_mean=float(np.mean([row["preceding_extra_copies"] for row in sample])),
            used_ram_fraction_mean=float(np.mean([row["used_ram_fraction"] for row in sample])),
            used_ssd_fraction_mean=float(np.mean([row["used_ssd_fraction"] for row in sample]))))
    return output


def summarize_positions(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    for values, sample in sorted(grouped.items()):
        unique = sum(row["unique_conditional_two_row_matrix"] for row in sample)
        result.append(dict(zip(keys, values), position_blocks=len(sample),
                           unique_conditional_two_row_blocks=unique, unique_fraction=unique / len(sample),
                           observed_path_free_tokens_mean=float(np.mean([row["free_tokens"] for row in sample]))))
    return result


def audit(run):
    run = Path(run).resolve()
    if not run.is_relative_to(RESULTS.resolve()) or run == RESULTS.resolve():
        raise ValueError("run must be below runs/results/REBUILD163")
    cfg, registered = read_json(run / "config.json"), read_json(run / "identity.json")
    if cfg.get("experiment") != "REBUILD163":
        raise ValueError("wrong experiment")
    engine_hash = hashlib.sha256(CURRENT_ENGINE.read_bytes()).hexdigest()
    if engine_hash != registered["engine_sha256"]:
        raise ValueError("native catalog does not match the recorded run")
    dll = load_library()
    catalog = read_catalog(dll)
    need = catalog.stages[:, 6:8].astype(np.int64)
    if not np.array_equal(need, catalog.stages[:, 6:8]):
        raise ValueError("requirements are not exact integers")
    capacities, notices = {}, []
    stages, blocks, positions, calls = [], [], [], []
    for path in sorted((run / "trajectories").glob("*.choices.jsonl")):
        tag = path.name.removesuffix(".choices.jsonl")
        identity = tag_fields(tag)
        scene = identity["scene"]
        if scene not in capacities:
            with Environment(dll, scene, 168) as env:
                before = env.report()
                frame = env.resources()
                after = env.report()
                if before != after or before.time != 0 or before.arrived != 0:
                    raise ArithmeticError("capacity audit advanced a physical environment")
            caps = frame[32:96].reshape(2, 32).T
            if np.any(caps <= 0) or not np.array_equal(caps, caps.astype(np.int64)):
                raise ValueError("invalid static quota frame")
            capacities[scene] = caps.astype(np.int64)
        caps = capacities[scene]
        step_records = {row["period"]: row for row in jsonl(path.parent / (tag + ".steps.jsonl"), notices)}
        terminal_path = path.parent / (tag + ".terminal.json")
        outcome = read_json(terminal_path)["status"] if terminal_path.exists() else "not_yet_terminal"
        for choice in jsonl(path, notices):
            case = dict(tag=tag, **identity, period=choice["period"], trajectory_outcome=outcome,
                        physical_step_recorded=choice["period"] in step_records)
            trace = choice["trace"]
            cover = unpack(next(record["matrix"] for record in trace if record["kind"] == "count"))
            if not np.array_equal(cover.sum(1), np.ones(22)):
                raise ValueError("recorded initial cover is not one copy per stage")
            matrix, selected_stages = np.zeros((22, 32), dtype=np.uint8), set()
            chosen_counts = np.zeros(22, dtype=np.int64)
            for index, record in enumerate(trace):
                if not np.array_equal(matrix, unpack(record["matrix"])):
                    raise ValueError("recorded trace matrices do not follow recorded choices")
                kind = record["kind"]
                if kind == "cover":
                    matrix[record["stage"], record["action"]] = 1
                elif kind == "count":
                    if selected_stages.intersection(record["pair"]):
                        raise ValueError("a stage's quantity was selected twice")
                    selected_stages.update(record["pair"])
                    block, rows = count_cases(record, matrix, cover, caps, need, catalog.stages, case, index)
                    chosen_counts[record["pair"]] = block["chosen"]
                    blocks.append(block)
                    stages.extend(rows)
                elif kind in ("place", "terminal_place"):
                    row, replacement = position_case(record, matrix, caps, need, case, index)
                    positions.append(row)
                    matrix[record["pair"]] = replacement
                elif kind != "pair":
                    raise ValueError("unknown recorded factor")
                if np.any(matrix.T @ need > caps):
                    raise ValueError("recorded prefix violates static quotas")
            if (selected_stages != set(range(22)) or np.any(matrix.sum(1) < 1)
                    or not np.array_equal(matrix.sum(1), chosen_counts)
                    or matrix.sum(1).tolist() != choice["counts"] or int(matrix.sum()) != choice["total"]):
                raise ValueError("final recorded matrix/count mismatch")
            if choice["period"] in step_records:
                actual = step_records[choice["period"]]["packed"]
                if np.packbits(matrix).tobytes().hex() != actual:
                    raise ValueError("executed matrix differs from reconstructed raw decisions")
            calls.append(dict(**case, total=choice["total"], singletons=int((matrix.sum(1) == 1).sum())))
    output = run / "constraint-audit"
    output.mkdir(exist_ok=True)
    write_csv(output / "stage-cases.csv", stages)
    write_csv(output / "position-cases.csv", positions)
    write_csv(output / "calls.csv", calls)
    with (output / "count-blocks.jsonl").open("w", encoding="utf8") as stream:
        for block in blocks:
            stream.write(json.dumps(block, ensure_ascii=False, allow_nan=False) + "\n")
    base = ["seed", "population", "update"]
    for name, keys in (("by-update", base), ("by-block", base + ["block"]),
                       ("by-band", base + ["band"]), ("by-stage", base + ["stage", "service"]),
                       ("by-service", base + ["service"])):
        write_csv(output / (name + ".csv"), summarize_counts(stages, keys))
    for name, keys in (("position-by-update", base + ["kind"]), ("position-by-block", base + ["block"])):
        write_csv(output / (name + ".csv"), summarize_positions(positions, keys))
    (output / "static-resources.json").write_text(json.dumps(dict(engine_sha256=engine_hash,
        stage_catalog=catalog.stages.tolist(), capacities={str(k): v.tolist() for k, v in capacities.items()}),
        ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    summary = dict(experiment="REBUILD163", run=str(run),
        analysis_utc=datetime.now(timezone.utc).isoformat(), run_state=read_json(run / "status.json").get("state"),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        recorded_calls=len(calls), recorded_calls_by_outcome=dict(Counter(row["trajectory_outcome"] for row in calls)),
        calls_without_recorded_physical_step=sum(not row["physical_step_recorded"] for row in calls),
        stage_cases=len(stages), position_blocks=len(positions), physical_steps_executed_by_audit=0,
        cold_resource_frames_read=len(capacities),
        counts_by_seed_population=summarize_counts(stages, ["seed", "population"]),
        counts_by_seed_population_band=summarize_counts(stages, ["seed", "population", "band"]),
        positions_by_seed_population_kind=summarize_positions(positions, ["seed", "population", "kind"]),
        definitions=[
            "Pre-count forced means the selected stage cannot exceed one for ANY positive partner count, with the other twenty rows fixed.",
            "Partner tradeoff means the selected stage could exceed one in the joint support, but not after fixing the actually selected partner count. It is not pre-count forced.",
            "Voluntary with fixed-partner room means the joint network selected one although more remains feasible with that same partner count.",
            "These are conditional physical-resource constraints after earlier neural decisions, not REBUILD154 artificial candidate restrictions; they do not prove global infeasibility.",
            "The recorded initial one-copy cover is a diagnostic reference only. Earlier count AND location changes jointly alter available resources; this audit does not identify a count-only causal effect.",
            "Early blocks are 0-3, middle 4-6, late 7-10. Exact per-block tables are also provided.",
            "Every recorded complete decision is included, including protected failures and active trajectories. Actual physical-step presence is separately marked.",
            "Tables count stage cases and deployment calls, not independent episodes. Probe shared prefixes are correlated and are reported separately from the deployed-policy populations.",
            "Zero uniform path log probability is equivalent to a unique legal two-row matrix at these fixed counts and other twenty rows, because exact prefix masks admit all completions.",
            "Free-token counts describe the observed position path. exp(-uniform_logp) is NOT reported as the number of legal matrices.",
            "Cold resources use the registered engine's static RAM/SSD quotas; no observer, actor, weights, alternative rollout, solver or physical step is invoked.",
            "Running-log analysis is provisional and non-atomic; rerun after completion for final totals."
        ], notices=notices)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    arguments = parser.parse_args()
    summary = audit(arguments.run)
    print(json.dumps({key: summary[key] for key in (
        "run", "run_state", "recorded_calls", "stage_cases", "position_blocks",
        "physical_steps_executed_by_audit", "counts_by_seed_population",
        "positions_by_seed_population_kind")}, ensure_ascii=False, indent=2))
