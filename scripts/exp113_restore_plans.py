"""Regenerate omitted synthetic plans and verify registered hashes; zero GS."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.exp113_run import ROOT,read,sha,source_world
from edge_d.user_lifecycle import UserPlan

def main():
    p=read(ROOT/'protocol.json');cfg=read('configs/exp112_lifecycle.json')
    for case in p['cases']:
        target=ROOT/f"plans/{case['plan']}.json"
        if target.exists():assert sha(target)==p['plans'][case['id']]['sha256'];continue
        plan=UserPlan.generate(cfg,case['plan'],case['mode'],source_world(case).w.regions)
        assert plan.identity==p['plans'][case['id']]['identity']
        draft=target.with_suffix('.regenerated.json');plan.save(draft)
        assert sha(draft)==p['plans'][case['id']]['sha256']
        draft.replace(target)
    print('Registered plans verified; zero physical GS.')
if __name__=='__main__':main()
