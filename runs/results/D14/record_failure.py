from pathlib import Path
import json
root=Path('runs/results/D14')
for arm in ('baseline','relational'):
 p=root/f'train-{arm}'
 progress=json.loads((p/'progress.json').read_bytes())
 error={'status':'interrupted_report_check','failure_physical_s':14100,'last_complete_checkpoint':progress['checkpoint'],'reason':'Naive floating-point reporting cancellation; stable ledger check verified on exact recovered state','recovery_report':'../recovery01/recovery.json','resumed_work_unit':f'../resume-{arm}'}
 (p/'failure.json').write_text(json.dumps(error,indent=2)+'\n',encoding='utf-8')
