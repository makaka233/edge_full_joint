"""Five real periods: two per DLL and one restored continuation."""
from pathlib import Path
import json

import numpy as np

from verify_rebuild51 import prepare, SEEDS, action, SCALE
from training.environment import Environment, load_library
from training.trajectory import advance_joint

root = Path("runs/results/REBUILD58")
old, layouts = prepare()
new = load_library(root / "engine.dll")
seed = SEEDS[0]
first, last = (layouts[seed][key] for key in ("R0", "R1"))
state = root / "engineering.state"


def capture(env):
    r = env.report()
    if hasattr(env.dll, "rebuild58_risk"):
        risk = env.risk()
        assert not risk["reason"] and risk["pending"] == r.pending
        np.testing.assert_allclose(risk["area"], r.area, rtol=1e-8)
    return vars(r), env.audit(), env.breakdown()


with Environment(old, seed, 2, occupancy=True) as original:
    advance_joint(original, action(first), SCALE, 2)
    target = capture(original)
    observation = original.observe()[0]
    advance_joint(original, action(last), SCALE, 2)
    final = capture(original)
    assert final[0]["done"]

with Environment(new, seed, 2, occupancy=True) as env:
    advance_joint(env, action(first), SCALE, 2)
    assert capture(env) == target
    np.testing.assert_array_equal(observation, env.observe()[0])
    env.save(state)
    clock = env.risk()
    advance_joint(env, action(last), SCALE, 2)
    assert capture(env) == final
    end = env.risk()

with Environment(new, seed, 2, occupancy=True) as env:
    env.restore(state)
    assert capture(env) == target and env.risk() == clock
    advance_joint(env, action(last), SCALE, 2)
    assert capture(env) == final and env.risk() == end
with Environment(old, seed, 2, occupancy=True) as env:
    try:
        env.restore(state)
    except RuntimeError:
        pass
    else:
        raise AssertionError("incompatible checkpoint accepted")
(root / "comparison.json").write_text(json.dumps(dict(periods=5, first=target, last=final,
                                                     clock=end), indent=2))
print("5 periods including restore: exact agreement", final[0])
