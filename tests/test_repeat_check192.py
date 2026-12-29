import pytest
import numpy as np
import io
from pathlib import Path
from research.REBUILD192 import repeat_check as check


def test_exact_repetition(monkeypatch):
    changed=set()
    original=np.load

    def read(path):
        if path.name=="sources.json":
            return {"a":1}
        if path.name=="summary.json":
            return {"results":{"x":1},"wall":1}
        return {"a":[{"actor_s":(path.parent.name=="a"),"delay":int(path in changed)}]}

    def load(path,**kwargs):
        raw=io.BytesIO()
        np.savez(raw,**{str(i):np.array(int(path in changed)) for i in range(18)})
        raw.seek(0)
        return original(raw,**kwargs)

    monkeypatch.setattr(check,'read',read)
    monkeypatch.setattr(Path,'read_bytes',lambda p:b"1")
    monkeypatch.setattr(np,'load',load)
    x,y=Path('a'),Path('b')
    assert len(check.aligned(x,y))==8
    changed.add(y/"40.json")
    with pytest.raises(ValueError,match='repeat record'):
        check.aligned(x,y)
    changed.clear()
    changed.add(y/"43_h8_balance-48-base_0.npz")
    with pytest.raises(ValueError,match='repeat differs'):
        check.aligned(x,y)
