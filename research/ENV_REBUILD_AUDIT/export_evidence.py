"""Publish small evidence and an immutable index; keep bulk ledgers at their source."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
from research.ENV_REBUILD_AUDIT.credit_audit import write

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    dest=Path('runs/results/ENV_REBUILD_AUDIT');dest.mkdir(parents=True,exist_ok=True)
    index=[];periods=[]
    for phase in ('R0_BASELINE','R1_PLACEMENT_VALUE','R2_AGENT_CONTRIBUTIONS','R2_COUNTERFACTUAL'):
        root=a.runtime/phase
        for source in root.rglob('*'):
            if not source.is_file() or 'private' in source.parts or 'private_config' in source.parts:continue
            rel=source.relative_to(a.runtime)
            index.append(dict(path=str(source),relative_path=str(rel),bytes=source.stat().st_size,sha256=digest(source)))
            keep=(source.suffix=='.png' or source.name in ('receipt.json','metrics.json','task.json','layout.json','policy_diagnostics.json','pairs.json','factual.json','failure.txt') or 'registration' in source.name or 'selection_' in source.name or source.name=='registered_tasks.json')
            if keep:
                target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            if source.name=='periods.jsonl':
                for line in source.read_text(encoding='utf-8').splitlines():
                    r=json.loads(line)
                    periods.append(dict(run=str(source.parent.relative_to(a.runtime)),**{k:r.get(k) for k in ('period','action','requests','completed','censored','drops','e2e_completed','e2e_penalized','p99','reward_raw','holding_cost','switch_cost','backlog_in','backlog_out','trace_sha256','active_matrix','candidate_matrix','changed_bits','added_replicas','removed_replicas','conservation_error','capacity_error')}))
    write(dest/'raw_physical_periods.csv',periods)
    (dest/'evidence_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    logs=dest/'logs';logs.mkdir(exist_ok=True)
    for source in a.runtime.glob('*.log'):
        raw=source.read_bytes();encoding='utf-16' if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else 'utf-8'
        (logs/source.name).write_text(raw.decode(encoding,errors='replace'),encoding='utf-8')
    print(dict(indexed_files=len(index),raw_periods=len(periods),published=str(dest.resolve())))
if __name__=='__main__':main()
