"""Read REBUILD115 samples. No network evaluation or new deployment draws."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_rebuild115 as v


def one(file, digest, sha, opts, code):
    assert sha256(file.read_bytes()).hexdigest() == digest
    _, layout, reverse, mode, seed = file.stem.split("-")
    with np.load(file) as a:
        x, caps, scores, bits = [a[k] for k in ("x", "caps", "scores", "bits")]
        assert str(a["sha"]) == sha
    assert x.shape == (128, 22, 32)
    assert ((x == 0) | (x == 1)).all() and x.any(2).all()
    assert (x.transpose(0, 2, 1) @ v.NEED <= caps).all()
    order = list(range(32))[::1-2*int(reverse)]
    x = x[:, :, order]
    scores = scores[:, order]
    force = np.zeros_like(x)
    first16 = []
    if mode == "column":
        plan = v.column_plan(order, list(map(tuple, caps)), opts)
        pending = np.full(128, v.ALL)
        logp = np.zeros(128)
        for i, (n, masks, sub, future) in enumerate(plan):
            pos = x[:, :, i]
            w = np.exp((sub*scores[:, i]).sum(1))
            if i < 16:
                assert future[-1]
                first16.append((w[:, None]*sub).sum(0)/w.sum())
            z = np.full(128, w.sum())
            if not future[-1]:
                for j in np.flatnonzero(~future[code[pending]]):
                    ok = future[code[pending[j] & ~masks]]
                    must = np.bitwise_and.reduce(masks[ok])
                    force[j, :, i] = (must & v.BITS) != 0
                    z[j] = w[ok].sum()
            pending &= ~(pos @ v.BITS)
            assert future[code[pending]].all()
            logp += (pos*scores[:, i]).sum(1)-np.log(z)
        assert not pending.any() and (force <= x).all()
        np.testing.assert_allclose(bits, -logp/np.log(2), rtol=1e-11)
        missing = np.prod(1-np.array(first16), axis=0)
    else:
        left, right = np.exp(scores.reshape(22, 2, -1).mean(-1)).T
        missing = right/(left+right+left*right)
    return dict(mode=mode, seed=int(seed), layout=int(layout), reverse=int(reverse),
                x=x, scores=scores, bits=bits, force=force, missing=missing)


def stats(records):
    def array(field):
        return np.concatenate([r[field] for r in records])
    x, bits = array("x"), array("bits")
    n = x.sum(2)
    a = n.sum(1)
    counts = np.stack([x.reshape(len(x), 22, -1, w).any(3).sum(2)
                       for w in (32, 16, 8, 4, 2, 1)], -1)
    assert (np.diff(counts, axis=-1) >= 0).all()
    stages = []
    expected = np.mean([r["missing"] for r in records], 0)
    for group in v.GROUPS:
        sub = x[:, group, :]
        k = sub.sum(2)
        single = k == 1
        last = sub[:, :, -4:].any(2)
        first = sub[:, :, :4].any(2)
        missed = ~sub[:, :, :16].any(2)
        tail = ~sub[:, :, 16:].any(2)
        assert not (missed & tail).any()
        stages.append(dict(n=float(k.mean()), one=float(single.mean()),
                          all_one=float(single.all(1).mean()),
                          count_one=int(single.sum()), count_tail=int((single & last).sum()),
                          count_start=int((single & first).sum()),
                          end_only=float((single & last).mean()), start_only=float((single & first).mean()),
                          missing=float(missed.mean()), exact=float(expected[list(group)].mean()),
                          both=float((~missed & ~tail).mean()),
                          rank=sub.mean((0, 1)).tolist(),
                          groups=counts[:, group].mean((0, 1)).tolist(),
                          forced=float(array("force")[:, group].sum(2).mean()) if records[0]["mode"] == "column" else None))
    return dict(total=float(a.mean()), sd=float(a.std(ddof=1)), quantile=np.quantile(a,[0,.05,.5,.95,1]).tolist(),
                any_one=int((n == 1).any(1).sum()), empty=float((x.sum(1) == 0).sum(1).mean()),
                bits=float(bits.mean()), bit_sd=float(bits.std(ddof=1)),
                ram_ssd=(n.mean(0) @ v.NEED/[864, 13504]).tolist(),
                mean_score=float(np.mean([r["scores"].mean() for r in records])),
                single=float((n == 1).sum(1).mean()), rows=n.mean(0).tolist(),
                single_rows=(n == 1).mean(0).tolist(), stages=stages)


def main():
    data = (v.OUT/"r1-audit.json").read_bytes()
    cfg = json.loads(data)
    code = v.codes()
    opts = {c: v.options(c) for c in v.CAP}
    records = [one(v.OUT/f, h, cfg["sha"], opts, code) for f, h in cfg["files"].items()]
    assert len(records) == 40
    for r in records:
        mate, = [z for z in records if z["mode"] != r["mode"] and
                 all(r[k] == z[k] for k in ("seed", "layout", "reverse"))]
        np.testing.assert_array_equal(r["scores"], mate["scores"])
    ref = cfg["reference"]
    p = np.array(ref["pmfs"])
    n = p @ np.arange(33)
    g = np.array([len(group) for group in v.GROUPS])
    base = dict(total=float(g @ n), n=n.tolist(), one=p[:, 1].tolist(), single=float(g @ p[:, 1]),
                ram_ssd=((g*n) @ np.array(v.TYPES)/[864, 13504]).tolist())
    out = dict(source=sha256(data).hexdigest(), sha=cfg["sha"], uniform=base)
    for m in ("tree", "column"):
        for s in [0, *cfg["seeds"], "net"]:
            pool = [r for r in records if r["mode"] == m and
                    ((s == "net" and r["seed"] != 0) or r["seed"] == s)]
            out[f"{m}-{s}"] = stats(pool)
            if s in (0, "net"):
                for c in (115401, 115402):
                    for rev in (0, 1):
                        out[f"{m}-{s}-{c}-{rev}"] = stats([r for r in pool if
                                                          r["layout"] == c and r["reverse"] == rev])
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
