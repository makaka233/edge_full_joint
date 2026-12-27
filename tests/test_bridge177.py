"""Native stream regression. Random capacity-feasible fixtures are never training data."""

from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.bridge177 import ROOT, Stream, build


def random_fixture(state, seed):
    rng = np.random.default_rng(seed)
    for _ in range(100):
        x = np.zeros((22, 32), dtype=np.uint8)
        left = state["nodes"][:, 1:3].copy()
        for item in rng.permutation(704):
            i, j = divmod(item, 32)
            need = state["stages"][i, 6:8]
            if np.all(need <= left[j]):
                x[i, j] = 1
                left[j] -= need
        if x.any(axis=1).all():
            return x
    raise AssertionError("unable to construct a random physical fixture")


class BridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = build()

    def assert_identical(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key, value in left.items():
            np.testing.assert_array_equal(value, right[key], err_msg=key)

    def test_illegal_input_cannot_advance_clock(self):
        with Stream(self.dll, 177001, periods=2) as stream:
            initial = stream.fingerprint()
            for value in [0, 0.3, 1]:
                with self.assertRaises(ValueError):
                    stream.step(np.full((22, 32), value))
                self.assertEqual(initial, stream.fingerprint())
                self.assertEqual(stream.observe()["t"], 0)

    def test_live_checkpoint_fork_and_settlement(self):
        with ExitStack() as stack:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT))
            live = stack.enter_context(Stream(self.dll, 177001, periods=2))
            initial = live.observe()
            self.assertEqual(initial["routes"].shape, (32, 32, 104))
            self.assertFalse(initial["valid"].any())
            action = random_fixture(initial, 12)
            before = live.step(action)
            self.assertFalse(before["done"])
            self.assertGreater(before["pending"], 0)
            boundary = live.observe()
            self.assertEqual(boundary["valid"].sum(), 8)
            np.testing.assert_array_equal(action, boundary["previous"])
            snapshot = Path(tmp) / "boundary.bin"
            live.save(snapshot)
            self.assertTrue(Path(str(snapshot) + ".demand").is_file())
            restored = stack.enter_context(Stream(self.dll, 177001, periods=2))
            restored.restore(snapshot)
            fork = stack.enter_context(live.fork())
            for other in [fork, restored]:
                self.assert_identical(boundary, other.observe())
                self.assertEqual(live.fingerprint(), other.fingerprint())
            last = random_fixture(boundary, 13)
            final = live.step(last)
            for other in [fork, restored]:
                self.assert_identical(final, other.step(last))
                self.assertEqual(live.fingerprint(), other.fingerprint())
            self.assertTrue(final["done"])
            self.assertGreater(final["tail"], 0)
            self.assertEqual(final["pending"], 0)
            self.assertEqual(final["arrived"], final["completed"])
            self.assertAlmostEqual(before["cost"] + final["cost"], final["delay"], places=4)
            with self.assertRaises(RuntimeError):
                live.save(snapshot)
            with self.assertRaises(RuntimeError):
                live.observe()


if __name__ == "__main__":
    unittest.main()
