"""Zero-GS regression against pre-cleanup EXP115 runtime evidence."""
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch
from edge_joint import matched_service as service, runtime, experiment

ROOT=Path(__file__).resolve().parents[1]

class Mainline(unittest.TestCase):
    def test_frozen_baseline_and_model_identity(self):
        torch.set_num_threads(1)
        fixture=runtime.read(ROOT/'tests/fixtures/mainline_baseline.json')
        with tempfile.TemporaryDirectory() as temp:
            previous=service.ROOT
            try:
                service.ROOT=Path(temp)
                for r in fixture['records']:
                    service.install(r['arm'])
                    learner=service.Learners(r['seed'])
                    self.assertEqual(learner.hashes(),r['initial'])
                    self.assertEqual(dataclasses.asdict(learner.cfg),r['config'])
                    env=service.world(r['case'],fixture['candidate'])
                    self.assertEqual(env.w.user_plan.identity,r['plan'])
                    data=dict(nodes=env.w.nodes.tolist(),stages=env.w.stages.tolist(),links=env.c.links,
                        paths=env.w.path_seconds_per_mbit.tolist(),
                        requests=[[a.time,a.user,a.service,a.access] for a in env.w.arrivals(0,24,None)],
                        physics=dict(cost=env.cost,tail=env.tail,penalty=env.failure_penalty))
                    self.assertEqual({k:runtime.fp(v) for k,v in data.items()},r['world'])
                    self.assertEqual(hasattr(learner,'t'),r['arm']=='multi')
                    self.assertEqual(len(env.c.links),52)
                    self.assertEqual(len(env.w.directed),104)
                    self.assertEqual(env.K,28 if r['arm']=='multi' else 10)
            finally:service.ROOT=previous
        self.assertFalse([n for n in sys.modules if n.startswith('scripts.exp')])

    def test_frozen_files(self):
        identity=runtime.read(runtime.FROZEN/'identity.json')
        for filename,record in identity.items():
            if filename!='base':self.assertEqual(runtime.sha(runtime.FROZEN/filename),record['sha256'])

if __name__=='__main__':unittest.main()
