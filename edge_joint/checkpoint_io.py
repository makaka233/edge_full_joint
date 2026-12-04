"""EXP112-only durable atomic publication with bounded Windows lock retries."""
import json
import os
import tempfile
import time
from pathlib import Path

DELAYS=(.05,.1,.2,.4,.8,1.6,3.2,3.2,3.2)
LOG=Path('runs/results/mainline/checkpoint_io.jsonl')

def event(record):
    LOG.parent.mkdir(parents=True,exist_ok=True)
    with LOG.open('a',encoding='utf8') as f:
        f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def atomic(path,write):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    temp=Path(name);retries=0
    try:
        # Serialize exactly once: retries only publish the already fsynced bytes.
        with os.fdopen(fd,'wb') as f:
            write(f);f.flush();os.fsync(f.fileno())
        while True:
            try:os.replace(temp,path);break
            except PermissionError as ex:
                if getattr(ex,'winerror',None) not in (None,5,32,33) or retries>=len(DELAYS):raise
                event(dict(kind='replace_retry',target=str(path),temporary=str(temp),retry=retries+1,error=str(ex),time=time.time()))
                time.sleep(DELAYS[retries]);retries+=1
        if retries:event(dict(kind='replace_recovered',target=str(path),retries=retries,time=time.time()))
    except BaseException as ex:
        # Keep the old committed checkpoint AND the new temporary bytes for audit.
        event(dict(kind='save_failed',target=str(path),temporary=str(temp),retries=retries,error=repr(ex),time=time.time()))
        raise

def publish(path,state):
    import torch
    atomic(path,lambda f:torch.save(state,f))

def checks():
    from unittest.mock import patch
    import torch
    from edge_joint.adaptive_storage import random_state
    import edge_joint.checkpoint_io as module
    real_replace=os.replace;serializations=[];attempts=[]
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/'checkpoint.pt';p.write_bytes(b'old');log=Path(folder)/'events.jsonl'
        def flaky(src,dst):
            attempts.append(1)
            if len(attempts)<=3:raise PermissionError('simulated temporary lock')
            return real_replace(src,dst)
        state={'rng':random_state(),'value':torch.tensor([1.,2.])}
        def write(f):serializations.append(1);torch.save(state,f)
        with patch.object(module,'LOG',log),patch.object(module.os,'replace',flaky),patch.object(module.time,'sleep'):
            atomic(p,write)
        assert len(serializations)==1 and len(attempts)==4
        assert torch.equal(torch.load(p,weights_only=False)['value'],state['value'])
        original=p.read_bytes()
        with patch.object(module,'LOG',log),patch.object(module.os,'replace',side_effect=PermissionError('persistent lock')) as call,patch.object(module.time,'sleep'):
            try:atomic(p,lambda f:f.write(b'new-state'))
            except PermissionError:pass
            else:raise AssertionError('Persistent error was swallowed')
            assert call.call_count==len(DELAYS)+1
        assert p.read_bytes()==original
        assert any(f.read_bytes()==b'new-state' for f in Path(folder).glob('*.tmp'))
    return dict(passed=True,serialization_once=True,bounded_replace_attempts=10,maximum_retry_sleep=sum(DELAYS),old_checkpoint_preserved=True,failed_temp_preserved=True,physical_gs=0,gradients=0)
