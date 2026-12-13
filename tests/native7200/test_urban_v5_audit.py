"""Check archived V5 without solving, modifying checkpoints, or calling physics."""
import pytest
import torch

from edge_joint.native7200.validation import urban_v5_audit as audit
from edge_joint.native7200.validation import urban_v5_training as training
from edge_joint.native7200.validation import urban_v5_report as report


def test_physical_replay(tmp_path):
    root = audit.ROOT/'run'
    out = tmp_path/'audit'
    audit.run(root,out)
    check = audit.read(out/'check.json')
    assert check['updates']==32 and check['tapes']==34 and check['new_gs']==0
    assert len(audit._rows(out/'score_cross.csv'))==98
    assert len(audit._rows(out/'clocks.csv'))==28
    assert len(audit._rows(out/'pair_credit.csv'))==64
    sites = audit._rows(out/'site_scores.csv')
    assert len(sites)==192
    for tag in ('traffic','ocr'):
        for seed in ('15','16'):
            first,second = [float(r['delta']) for r in sites if r['service']==tag and
                            (r['policy'],r['version'],r['seed'])==('B','8',seed)]
            assert first==pytest.approx(second,abs=1e-12)
    assert len(training._read(root)[1])==32
    data = report._read(root)
    assert len(data)==28
    assert len(list(report._comparisons(data)))==60


@pytest.mark.parametrize('corrupt',['index','reward','actor','matrix','labels'])
def test_tampering_is_detected(monkeypatch,corrupt):
    torch.set_num_threads(1)
    hw = audit.city_profile()['hardware']
    root = audit.ROOT/'run'
    old_read = audit.read
    def patched(path):
        x = old_read(path)
        if path.name=='train_lock0.json':
            item = x['20271801']['s15_B_v0_d0']
            if corrupt=='index':
                item['tag']['index']=1
            if corrupt=='actor':
                item['tag']['model']='changed'
            if corrupt=='matrix':
                item['hex']='00'*112
        if path.name=='s15_A_v0_d0.jsonl' and corrupt=='reward':
            x['reward_raw']+=1
        if path.name=='update1.json' and corrupt=='labels':
            x['s15_B']['differences'][2]+=1
        return x
    monkeypatch.setattr(audit,'read',patched)
    with pytest.raises(ValueError):
        audit.replay(root,audit.cold(hw),hw,1)
