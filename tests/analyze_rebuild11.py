"""Offline analysis of REBUILD11. Never advance the environment."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import isclose

from verify_rebuild11 import CONTROL, DAY, EVENT, FORK, PERIOD, ROOT, WEEK, rows, write


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def checked(path, periods, start=1):
    log = rows(path)
    assert [x["tick"] for x in log] in [list(range(start, periods+1)),
                                        list(range(start, periods+2))]
    assert log[-1]["done"] and not log[-1]["pending"]
    previous = None
    for entry in log:
        t = entry["tick"]
        assert entry["done"] == (entry is log[-1])
        assert entry["tail"] == (t > periods)
        if entry["tail"]:
            assert periods*PERIOD <= entry["time"] <= t*PERIOD
            assert entry["arrived"] == previous["arrived"]
        else:
            assert entry["time"] == t*PERIOD
        audit = entry["audit"]
        assert entry["completed"] + entry["pending"] == entry["arrived"]
        assert sum(audit["counts"]) == entry["arrived"] <= audit["marks"]
        assert isclose(sum(audit["delay"]), entry["delay"], rel_tol=1e-8)
        if previous:
            assert all(previous[k] <= entry[k] for k in ("delay", "arrived", "completed"))
        previous = entry
    return log


def fingerprints(log):
    return [(r["audit"]["marks"], r["audit"]["fingerprint"]) for r in log if not r["tail"]]


def cumulative(log, t):
    if not t:
        return 0., 0
    # Attribute settlement to the final interval. Interior cuts use accrued area.
    r = log[-1] if t == log[-1]["tick"]-int(log[-1]["tail"]) else log[t-1]
    assert t <= r["tick"] <= t+1
    return r["delay"] + r["age"], r["arrived"]


def interval(log, start, end):
    d0, n0 = cumulative(log, start)
    d1, n1 = cumulative(log, end)
    assert d1 > d0 and n1 > n0
    return d1-d0, n1-n0


def ms(pairs):
    d, n = zip(*pairs)
    return 1000*sum(d)/sum(n)


def ranking(logs, keys, start, end):
    return {k: ms([interval(logs[k], start, end)]) for k in keys}


def pooled(records, seeds, keys, start, end):
    result = {}
    for k in keys:
        data = [interval(records[s][k], start, end) for s in seeds]
        n = sum(x[1] for x in data)
        result[k] = dict(ms=ms(data), requests=n, rate=n/(len(seeds)*(end-start)*PERIOD))
    return result


def best(values):
    return min(values, key=values.get)


def reversals(pre, post):
    return [a+"/"+b for a, b in combinations(pre, 2) if (pre[a]-pre[b])*(post[a]-post[b]) < 0]


def day_result(static, branch, keys, origin):
    pre = ranking(static, keys, 0, 2)
    post = ranking(static, keys, FORK, 12)
    switch = ranking(branch, keys, FORK, 12)
    whole = ranking(branch, keys, 0, 12)
    windows = [ranking(branch, keys, t, t+2) for t in range(FORK, 12, 2)]
    gain = {k: switch[origin]-v for k, v in switch.items()}
    blocks = {k: [win[origin]-win[k] for win in windows] for k in keys}
    return dict(pre=pre, post=post, reversals=reversals(pre, post),
                pre_best=best(pre), post_best=best(post), switch=switch,
                whole_gain_ms={k: whole[origin]-v for k, v in whole.items()},
                switch_gain_ms=gain, blocks_gain_ms=blocks,
                hindsight=best(switch), sustained=[k for k in keys if min(blocks[k]) > 0])


def group_result(static, branch, seeds, keys, origin, daily):
    whole = pooled(static, seeds, keys, 0, 12)
    switched = pooled(branch, seeds, keys, FORK, 12)
    hindsight = {s: daily[s]["hindsight"] for s in seeds}
    best_post = [interval(branch[s][hindsight[s]], FORK, 12) for s in seeds]
    best_all = [interval(branch[s][hindsight[s]], 0, 12) for s in seeds]
    fixed = min(whole, key=lambda k: whole[k]["ms"])
    gains = [daily[s]["switch_gain_ms"][hindsight[s]] for s in seeds]
    actual = [daily[s]["whole_gain_ms"][k] for s in seeds for k in keys if k != origin]
    blocks = [g for s in seeds for k in keys if k != origin
              for g in daily[s]["blocks_gain_ms"][k]]
    return dict(static=whole, fixed=fixed, switched=switched, keep=origin,
                hindsight_post_ms=ms(best_post), hindsight_day_ms=ms(best_all),
                post_gain_ms=switched[origin]["ms"]-ms(best_post),
                day_gain_vs_fixed_ms=whole[fixed]["ms"]-ms(best_all),
                switches=len(actual), whole_wins=sum(x > 0 for x in actual),
                whole_gain_range_ms=[min(actual), max(actual)],
                blocks=len(blocks), block_wins=sum(x > 0 for x in blocks),
                reversal_seeds=sum(bool(daily[s]["reversals"]) for s in seeds),
                any_gain=sum(x > 0 for x in gains),
                all_blocks=sum(hindsight[s] in daily[s]["sustained"] for s in seeds))


def week_result(static, seeds, keys):
    length = 84
    totals = pooled(static, seeds, keys, 0, length)
    fixed = min(totals, key=lambda k: totals[k]["ms"])
    by_day, by_period = {}, {}
    for width, target in [(12, by_day), (1, by_period)]:
        pieces, winners, margins = [], [], []
        for s in seeds:
            for t in range(0, length, width):
                scores = ranking(static[s], keys, t, t+width)
                k = best(scores)
                pieces.append(interval(static[s][k], t, t+width))
                winners.append(k)
                margins.append(sorted(scores.values())[1]-scores[k])
                if width == 12:
                    target.setdefault("days", []).append(dict(seed=s, day=t//12+1, ms=scores))
        target.update(wins=dict(Counter(winners)), min_margin_ms=min(margins), hindsight_ms=ms(pieces),
                      gap_ms=totals[fixed]["ms"]-ms(pieces))
    return dict(static=totals, fixed=fixed, daily=by_day, periods=by_period)


def analyze():
    assert read("status.json")["complete"]
    manifest = read("manifest.json")
    assert (tuple(manifest["event"]), tuple(manifest["control"]), tuple(manifest["week"])) == (
        EVENT, CONTROL, WEEK)
    keys = list(manifest["hashes"])
    assert keys == ["base", "A", "B", "C", "D"]
    for k in keys:
        assert sha256((ROOT/f"{k}.bin").read_bytes()).hexdigest() == manifest["hashes"][k]
    static, branch, daily = {}, {}, {}
    for s in DAY + WEEK:
        length = 84 if s in WEEK else 12
        fixed = {k: checked(ROOT/f"{s}-{k}.jsonl", length) for k in keys}
        reference = fingerprints(fixed[keys[0]])
        assert all(fingerprints(log) == reference for log in fixed.values())
        static[s] = fixed
    prefix = pooled(static, DAY, keys, 0, 2)
    origin = min(prefix, key=lambda k: prefix[k]["ms"])
    assert origin == read("prefix.json")["origin"]
    for s in DAY:
        hold = static[s][origin]
        branch[s] = {origin: hold}
        for k in keys:
            if k != origin:
                extension = checked(ROOT/f"{s}-{origin}-to-{k}.jsonl", 12, FORK)
                assert extension[0] == hold[FORK-1]
                full = hold[:FORK]+extension[1:]
                assert fingerprints(full) == fingerprints(hold)
                branch[s][k] = full
        daily[s] = day_result(static[s], branch[s], keys, origin)
    files = list(ROOT.glob("*.jsonl"))
    assert len(files) == 118
    ticks = sum(not row["tail"] for path in files for row in rows(path)) - 48
    assert ticks == 1944
    # Fork logs start with an already counted prefix. Count only new arrivals.
    logs = [rows(path) for path in files]
    requests = sum(log[-1]["arrived"] - (log[0]["arrived"] if log[0]["tick"] == FORK else 0)
                   for log in logs)
    result = dict(revision=manifest["commit"], periods=ticks, endpoints=len(files),
                  requests=requests, tails=sum(log[-1]["tail"] for log in logs),
                  prefix=prefix, origin=origin, day=daily,
                  event=group_result(static, branch, EVENT, keys, origin, daily),
                  control=group_result(static, branch, CONTROL, keys, origin, daily),
                  week=week_result(static, WEEK, keys))
    write(ROOT/"analysis.json", result)
    for group in ["event", "control", "week"]:
        print(group, json.dumps(result[group], indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs assertions")
    analyze()
