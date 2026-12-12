"""Packed inference weights must follow both live installs and physical restore."""
import numpy as np

from edge_joint.native7200.native_bridge import Runner
from edge_s.native7200 import StrictS


def test_s24_reinstall_and_restore(tmp_path):
    src, control, restored = Runner(), Runner(), Runner()
    try:
        rng = np.random.default_rng(14)
        obs = rng.random((64,32,24), dtype=np.float32)
        masks = rng.random((64,32)) > .4
        def actions(engine):
            return [engine.native_choose24(x,m) for x,m in zip(obs,masks)]

        first, second = StrictS(13).online, StrictS(14).online
        src.set_native_s24(first, seed=13)
        old = actions(src)
        src.set_native_s24(second)
        control.set_native_s24(second)
        assert old != actions(control)
        assert actions(src) == actions(control)
        src.arrivals([dict(arrival=i*.04,id=i,user=i,access=i%32,service=i%10)
                      for i in range(100)])
        src.advance(1.6)
        assert src.active() > 0
        restored.set_native_s24(first)
        restored.restore_physical(src.save_physical(tmp_path/'mid.bin'))
        assert actions(restored) == actions(control)
        for engine in (src,restored):
            engine.advance(6.)
            assert engine.verify()['code']==0
        assert src.statistics()==restored.statistics()
        assert src.macro(0)==restored.macro(0)
        assert src.save_physical(tmp_path/'direct.bin').read_bytes()==(
            restored.save_physical(tmp_path/'resumed.bin').read_bytes())
    finally:
        for engine in (src,control,restored):
            engine.close()
