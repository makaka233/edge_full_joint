"""After completion of run_experiments.py, audit and conduct frozen studies."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path('runs/results/REBUILD179')


def panel(name):
    run=name+'_P1'
    folder=ROOT/run
    if (folder/'complete.json').is_file():
        return
    cmd=[sys.executable,'-B','-u','-m','training.deployment','study179','--panel',name,
         '--run',run,'--source','P1','--workers','3']
    if folder.exists():
        cmd.append('--resume')
    with (ROOT/(run+'.log')).open('a',encoding='utf8') as out:
        info=datetime.now(timezone.utc).isoformat()+' '+' '.join(cmd)
        print(info,flush=True)
        print(info,file=out,flush=True)
        subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
        if not json.loads((folder/'complete.json').read_text())['complete']:
            raise RuntimeError(run)
    print(datetime.now(timezone.utc).isoformat(),name,'complete',flush=True)


if __name__=='__main__':
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    subprocess.run([sys.executable,'-B','-u','research/REBUILD179/analyze.py','all'],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(panel,['credit','interventions','bounds','horizons']))
