import json
from pathlib import Path
import tempfile
import unittest

import torch

from training.agentd_resume import boundary, equal_state


class ResumeTest(unittest.TestCase):
    def test_cumulative_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rows = [{"event": "updated", "task": i} for i in (1, 2)]
            rows.append(dict(event="finished", mode="train", tasks=2))
            log = path/"events.jsonl"
            log.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            self.assertEqual(boundary(path, 2, 20), rows)
            for previous, target in ((2, 2), (1, 20), (0, 1)):
                with self.assertRaises(ValueError):
                    boundary(path, previous, target)
            (path/"task003_routes.npy").touch()
            with self.assertRaises(ValueError):
                boundary(path, 2, 20)

    def test_exact_optimizer_state(self):
        def state(value):
            return {"state": {0: {"step": torch.tensor(2.), "exp_avg": torch.tensor([value])}}}
        equal_state(state(0.), state(0.))
        for value in (1.e-20, float("nan"), -0.):
            with self.assertRaises(ValueError):
                equal_state(state(0.), state(value))
