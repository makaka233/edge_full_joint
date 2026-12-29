"""Pair completed REBUILD182 panels to the original cached physical relaxation.

From the project root: python -B research/REBUILD182/match.py
Use --step 32 --sources G1 --check-only for a read-only mid-panel check.
The native simulator and the input generator are never built or loaded.
"""
import argparse
import json
import math
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from training import bound182

ROOT = bound182.ROOT
CACHE = ROOT / "LB_main" / "replay.json"
SEEDS = [182921, 182922, 182923]
SOURCES = ("G1", "G2", "L1", "L2")
# Identity of the original frozen run. Other experiments can edit the current
# native sources without changing the provenance of this particular replay.
CACHE_SHA = "7e402b90c210e4540babe1118df58881dd3e859eaf5bd0693bf04b7baea6b448"
DLL_SHA = "3e9fea7eca9befbca7af3d395519d29707507264b593cb74a0c173d4caf0ffbd"
DLL = ROOT / "agentd182_d7c66c5626ffc99a.dll"


def read(path):
    return json.loads(path.read_text("utf8"))


def verified_replay():
    sha = bound182.sha
    if sha(CACHE) != CACHE_SHA or sha(DLL) != DLL_SHA:
        raise ValueError("expected the frozen REBUILD182 replay and DLL")
    cache = read(CACHE)
    manifest = read(DLL.with_suffix(".json"))
    if (not cache["complete"] or cache["run"] != "LB_main" or cache["mode"] != 7
            or cache["periods"] != 168 or cache["seeds"] != SEEDS
            or [b["seed"] for b in cache["bounds"]] != SEEDS
            or cache["visit_margin_s"] != bound182.MARGIN
            or manifest["sha256"] != DLL_SHA or manifest["sources"] != cache["sources"]
            or manifest["compiler"] != cache["build"]["compiler"]):
        raise ValueError("cached input and original DLL manifest do not match")
    for key, module in (("code_sha256", bound182), ("relaxation_sha256", bound182.bound180),
                        ("ledger_sha256", bound182.bound181)):
        if sha(Path(module.__file__)) != cache[key]:
            raise ValueError(f"restore original lower-bound code for {module.__name__}")
    return cache


def verify_panel(cache, source, step):
    kind = "main" if step == 1280 else "mid"
    name = f"{kind}_{source}_{step:04d}"
    folder = bound182.directory(name)
    training = bound182.directory(source)
    train = read(training / "run.json")
    ev = read(folder / "summary.json")
    cfg, opt = train["config"], ev["config"]
    variant = "graph" if source.startswith("G") else "shared"
    checkpoint = training / f"step_{step:04d}.pt"
    if (train["init"] != "random" or cfg["command"] != "train182" or cfg["run"] != source
            or cfg["seed"] != 182000 + int(source[1]) or cfg["mode"] != 7 or cfg["updates"] != 1280
            or cfg["variant"] != variant or ev["variant"] != variant or not ev["complete"]
            or opt["step"] != step or opt["source"] != source or opt["seeds"] != SEEDS
            or opt["modes"] != [7] or opt["fixed"] or opt["ablate"] != "none"
            or opt["temp"] != (None if kind == "main" else .18)
            or sorted(r["seed"] for r in ev["flows"]) != SEEDS
            or any(r["mode"] != 7 or r["decisions"] != 168 or not 0 <= r["replay"] <= 1.e-7
                   for r in ev["flows"])
            or ev["weight"] != bound182.sha(checkpoint)):
        raise ValueError(f"panel or checkpoint identity mismatch in {name}")
    expected = .18 + .82*math.exp(-step/55.) if kind == "main" else .18
    if not math.isclose(ev["temperature"], expected, rel_tol=0, abs_tol=1.e-14):
        raise ValueError(f"unexpected temperature in {name}")
    for record in (train, ev):
        if (record["dll"] != DLL.name or record["dll_sha256"] != DLL_SHA
                or record["native"] != cache["sources"]):
            raise ValueError(f"different training or evaluation simulator in {name}")
    for module in ("agents/policy182.py", "agents/policy180.py", "agents/policy178.py", "agents/reach178.py"):
        if train["sources"][module] != ev["sources"][module]:
            raise ValueError(f"actor changed at evaluation in {name}: {module}")
    return name, dict(checkpoint_sha256=ev["weight"], train_commit=train["version"],
                      evaluation_commit=ev["version"], temperature=ev["temperature"],
                      mean_s=ev["aggregate"]["7"]["mean_s"])


def match(sources, step):
    cache = verified_replay()
    evidence = dict(verify_panel(cache, source, step) for source in sources)
    # This function validates each log hash and compares all 168 input
    # fingerprints, resource frames, factor matrices and settlement ledgers.
    paired, panels, pending = bound182.comparisons(cache, list(evidence))
    if pending or len(paired) != len(sources)*len(SEEDS) or len(panels) != len(sources):
        raise ValueError("incomplete panel")
    for panel in panels:
        info = evidence[panel["run"]]
        if (not math.isclose(panel["mean_s"], info["mean_s"], rel_tol=2.e-8)
                or panel["arrived"] != cache["aggregate"]["arrived"]):
            raise ValueError(f"wrong pooled cost or count in {panel['run']}")
    return dict(complete=True, seeds=SEEDS, mode=7, periods=168, step=step,
                replay_sha256=CACHE_SHA, replay_commit=cache["commit"],
                dll=DLL.name, dll_sha256=DLL_SHA, manifest_sha256=bound182.sha(DLL.with_suffix(".json")),
                match_sha256=bound182.sha(Path(__file__)), evaluations=evidence,
                independent=cache["aggregate"], paired=paired, panels=panels,
                interpretation="The paired lower bound uses measured access residence. It relaxes "
                               "contention and joint placement. The remaining gap is an upper bound "
                               "on savings, with no guarantee of attainability.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--step", type=int, choices=(32, 512, 1000, 1280), default=1280)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        p.error("duplicate source")
    result = match(args.sources, args.step)
    if not args.check_only:
        output = CACHE.parent / f"matched_{args.step:04d}_{'_'.join(args.sources)}.json"
        if output.exists():
            if read(output) != result:
                raise FileExistsError(f"preserving conflicting evidence at {output}")
        else:
            bound182.publish(output, result)
        print(output)
    print(json.dumps(result["panels"], allow_nan=False))


if __name__ == "__main__":
    main()
