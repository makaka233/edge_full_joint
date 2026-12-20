"""REBUILD105. Cross-stage audit of stored evidence. Run from the project root."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import report_rebuild90 as physical
import report_rebuild91 as concurrency
import report_rebuild92 as sharing
import report_rebuild93 as timing
import report_rebuild98 as optimization
import report_rebuild104 as learning

ROOT = Path("runs/results")
DIGESTS = {
    90: "433cac9ae45bbb4da3d6e9eed391fd0178a5e24504b383cc7fc9313dbef9b9bc",
    91: "6b55c9866eec401593b5699a0daddbab805f84588f42ef19ffc2a807e3d8f3a7",
    92: "4aeb963c6300317a3a3b94f2b69f357cea9001cc6655af0268b5a96b6a79e811",
    93: "0695ca630cd87860da74b3398f0705d625cef9774fe0b992ebd1a41bd4236b52",
    98: "505c711a2ee56ba840608a70aa768f55a01f3843f23a6ca4a8a4e0ece4fab451",
    104: "fb854bc7b5b858a2b2327e60eef7374995e91f5af88263cec0f326c7c1dd39d4",
}
MOVES = ("ABD", "ABE", "ACD", "ACE", "BCD", "BCE")
ADDS = ("ABCD", "ABCE")


def close(x, y):
    assert math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-6), (x, y)


def read(i, digest):
    filename = {90: "r1-report", 97: "r2-offline"}.get(i, "r1-offline")
    raw = (ROOT/f"REBUILD{i}"/f"{filename}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(raw)


def sources():
    if not __debug__:
        raise ValueError("enable assertions")
    saved = {i: read(i, h) for i, h in DIGESTS.items()}
    assert physical.sha(Path("tests/fixtures/rebuild62/engine.dll")) == physical.ENGINE
    builds = {
        90: lambda: dict(experiment=physical.current(physical.ROOT/"r1"), archive=physical.archive()),
        91: lambda: dict(concurrency.report(), analysis_file_sha256=physical.sha(Path(concurrency.__file__))),
        92: lambda: dict(sharing.audit(), version=dict(source_sha256=physical.sha(Path(sharing.__file__)),
                                                      input=concurrency.DIGEST)),
        93: timing.analyze, 98: optimization.report, 104: learning.report,
    }
    refs = {}
    for i, fn in builds.items():
        expected = saved[i]
        actual = json.loads(json.dumps(fn(), allow_nan=False))
        if i == 90:
            sha = expected["experiment"]["manifest"]["sha"]
        elif i == 92:
            sha = expected["version"].pop("commit")
        else:
            sha = expected.pop("analysis_sha")
            if i != 91:
                actual.pop("analysis_sha")
        assert actual == expected, i
        refs[i] = dict(sha=sha, digest=DIGESTS[i])
    for i in range(94, 98):
        src = saved[98]["inputs"][str(i)]
        refs[i] = dict(sha=src["offline"], digest=src["offline_digest"])
    for i in range(99, 104):
        src = saved[104]["sources"][str(i)]
        refs[i] = dict(sha=src["analysis"], digest=src["digest"])
    for i in (94, 97, 103):
        saved[i] = read(i, refs[i]["digest"])
    assert set(refs) == set(range(90, 105))
    assert saved[90]["experiment"]["end_digest"] == saved[91]["input_digest"] == saved[92]["version"]["input"]
    assert saved[103]["old"] == [saved[i]["input_sha256"] for i in (94, 97)]
    return saved, refs


def mean(rows, fn):
    return math.fsum(r["n"]*fn(r) for r in rows)/sum(r["n"] for r in rows)


def opportunities(rows, actions):
    keys = ("ABC",)+actions
    fixed = {k: mean(rows, lambda r: r["gain"][k]) for k in keys}
    best = max(fixed, key=fixed.get)
    winners = [max(keys, key=r["gain"].get) for r in rows]
    oracle = mean(rows, lambda r: max(r["gain"][k] for k in keys))
    low_busy = mean(rows, lambda r: r["gain"][max(keys, key=r["busy"].get)])
    return dict(fixed=fixed, best=best, oracle=oracle, gap=oracle-fixed[best],
                winners=winners, low_busy=low_busy, loss=oracle-low_busy)


def initial(saved, group):
    rows = []
    for seed, v in sorted(saved[103][group].items()):
        old = group == "discovery"
        data = saved[94]["seeds"][seed] if old else saved[103]["data"][seed]
        raw = data["rows"]
        n = v["n"]
        gain = dict(ABC=0., **v["gain"])
        busy = {"ABC": 0.}
        for k in ADDS+MOVES:
            assert raw[k]["n"] == raw["ABC"]["n"] == n
            close(gain[k], 1000*(raw["ABC"]["area"]-raw[k]["area"])/n)
            busy[k] = 1000*sum(raw["ABC"][s]-raw[k][s] for s in ("cpu", "wire"))/n
            close(gain[k]-busy[k], v["breakdown"][k]["remainder"])
        options = ("ABC",)+ADDS+MOVES
        r = dict(seed=seed, n=n, gain=gain, busy=busy, best=max(options, key=gain.get),
                 least_busy=max(options, key=busy.get))
        for label, a, b in [("add", "ABC", "ABCD"), ("release", "ABCD", "ABD"), ("swap", "ABC", "ABD")]:
            g, u = gain[b]-gain[a], busy[b]-busy[a]
            r[label] = dict(gain=g, busy=u, extra=g-u)
        for metric in r["swap"]:
            close(r["swap"][metric], r["add"][metric]+r["release"][metric])
        if old:
            p = saved[90]["experiment"]["per_seed"][seed]
            seq = saved[93]["seeds"][seed]
            assert n == seq["arrivals"] and p["dispatch"] == raw["ABCD"]["dispatch"]["D"]
            for key, j in (("ABC", 0), ("ABCD", 3)):
                close(p["regular"][j]["area"], raw[key]["area"])
            close(-gain["ABCD"], p["per_step_area_delta"][0]*1000/n)
            close(-gain["ABCD"], seq["full"][0])
            close(p["ms"][-1], saved[91]["seeds"][seed]["J"]*1000/p["arrivals"])
            shuffled = [-x for x in seq["full"][1:]]
            assert len(shuffled) == 16
            r.update(dispatch=p["dispatch"], shuffled=[min(shuffled), max(shuffled)])
        rows.append(r)
    totals = {k: {m: mean(rows, lambda r: r[k][m]) for m in rows[0][k]} for k in ("add", "release", "swap")}
    scopes = {k: opportunities(rows, a) for k, a in [("move", MOVES), ("add", ADDS), ("all", ADDS+MOVES)]}
    if group == "replication":
        close(scopes["all"]["oracle"], saved[104]["fresh"]["all"]["combined"])
    return dict(rows=rows, n=sum(r["n"] for r in rows), totals=totals, scopes=scopes)


def summarize(rows):
    out = {}
    for k in ("visible", "busy", "own"):
        wrong = [r for r in rows if r[k] != (r["gain"] > 0)]
        net = mean(rows, lambda r: r["gain"] if r[k] else 0)
        out[k] = dict(missed=sum(r["gain"] > 0 for r in wrong), harmful=sum(r["gain"] < 0 for r in wrong),
                      net=net, loss=mean(rows, lambda r: max(r["gain"], 0))-net)
    return dict(points=len(rows), n=sum(r["n"] for r in rows), tests=out,
                totals={k: mean(rows, lambda r: r[k]) for k in ("gain", "work", "extra", "target", "other")})


def dynamic(saved):
    index = {v["id"]: v for v in saved[104]["rows"]}
    rows = []
    for seed, data in sorted(saved[97]["seeds"].items()):
        for p in data["points"]:
            key = f"{seed[-1]}.{p['cut']:03}"
            anchor = index.pop(key)
            n = anchor["n"]
            assert n == p["first"]["n"]
            gain, work = p["first"]["ms"], p["cpu"]+p["wire"]
            target = p["service"][3]+p["service"][6]
            close(1000*anchor["first"]/n, gain)
            close(work+p["extra"], gain)
            close(sum(p["service"]), gain)
            d = anchor["decisions"]
            assert (target > 0) == d["own"] and (p["action"] == "X") == d["visible"]
            rows.append(dict(id=key, seed=seed, n=n, gain=gain, work=work, extra=p["extra"],
                             busy=work > 0, target=target, other=gain-target, own=d["own"], visible=d["visible"]))
    assert len(rows) == 32 and not index
    results = {k: summarize([r for r in rows if k != r["seed"]]) for k in ["all", *saved[97]["seeds"]]}
    return dict(rows=rows, omit=results)


def report():
    saved, refs = sources()
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip(),
                sources=refs, old=initial(saved, "discovery"), fresh=initial(saved, "replication"),
                dynamic=dynamic(saved))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True))
