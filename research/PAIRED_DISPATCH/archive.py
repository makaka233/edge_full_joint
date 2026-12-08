"""Package the cold-start comparison, raw measurements, and reproducible source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED


BASE='2d86f127effbe9536f611ed1dc4d9065115ccd0e'
BRANCH='research/queue-aware-policy-improvement'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scope',choices=('onset','all'),default='all')
    args=p.parse_args()
    root,native=args.root.resolve(),args.native.resolve()
    files={}
    def add(name,path):
        if not path.is_file():
            raise FileNotFoundError(path)
        if name in files:raise ValueError(name)
        files[name]=path
    def include(folder,patterns,prefix):
        for pat in patterns:
            for f in sorted(folder.glob(pat)):
                if f.is_file():
                    add(prefix+'/'+f.relative_to(folder).as_posix(),f)
    for arm in ('cold','off'):
        home=root/'onset'/arm
        include(home,['frozen/*/summary.json','frozen/*/windows.csv','snapshots/*/*.pt','snapshots/*/*.json',
                      'training/*/verified.json','training/episodes/paired/*/training/warmup_*.json'],
                'onset/'+arm)
    include(root/'early',['*.json'],'temperature')
    include(root/'report',['*.csv','*.png'],'figures-and-tables')
    if args.scope=='onset':
        add('switch-comparison/primary32_verification.json',root/'no_cold/report/primary32_verification.json')
        for seed in (20261113,20261117):
            for backend,folder,snaps in (('cold',root/'frozen',native/'snapshots'),
                                         ('no_cold',root/'no_cold'/'frozen',root/'no_cold'/'snapshots')):
                for case in ('925','926'):
                    name=f'native_{seed}_32_{case}'
                    for f in ('windows.csv','summary.json'):
                        add(f'full-168-window/{backend}/{name}/{f}',folder/name/f)
                for ext in ('pt','json'):
                    add(f'full-168-window/{backend}/models/{seed}/32.{ext}',snaps/str(seed)/f'32.{ext}')
        for name in ('default_entrypoint.log','default_regression.log'):
            add('source-checks/'+name,root/name)
        add('historical/five-seed-report.md',Path('research/COLD_START/RESEARCH_REVIEW.md'))
    else:
        include(root/'no_cold'/'report',['*.json','*.csv','*.png'],'switch-comparison')
        include(root/'no_cold',['frozen/*/summary.json','frozen/*/windows.csv','snapshots/*/*.pt',
                                'snapshots/*/*.json'],'no-cold')
        include(root,['frozen/*/windows.csv','frozen/*/summary.json','frozen/*/reused.json',
                      'algorithm_locked.json','verification.json','control_verification.json','restart*.json',
                      'no_cold13_restart_verification.json','default_entrypoint.log','default_regression.log',
                      'candidate/*/snapshots/*.pt','candidate/*/snapshots/*.json','candidate/*/dispatch_pairs.jsonl',
                      'candidate/*/cycles.jsonl','candidate/*/finished.json'],'paired-queue')
        for folder in ('mechanism','bounds','crossover','opportunity','prior_factual'):
            include(root/folder,['*.json','*.csv'],folder)
        include(native,['snapshots/*/*.pt','snapshots/*/*.json'],'original-joint')
    include(root/'cold_search',['layout.npy','*.csv','*.png','*.json',
            'train/*/*/*.json','train/*/*/*.csv','frozen/*/*/*.json','frozen/*/*/*.csv','weights/*/*'],
            'fixed-temperature-policy-search')
    for name in ('protocol.json','no_cold_protocol.json','onset_protocol.json','opportunity_protocol.json','cold_search_protocol.json'):
        add('protocols/'+name,Path(__file__).with_name(name))
    with TemporaryDirectory() as temp:
        scratch=Path(temp)
        branch=subprocess.check_output(['git','rev-parse','--abbrev-ref','HEAD'],text=True).strip()
        if branch!=BRANCH:raise ValueError('Unexpected active research branch')
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        bundle=scratch/'source.bundle'
        subprocess.run(['git','bundle','create',str(bundle),BRANCH,'^'+BASE],check=True)
        subprocess.run(['git','bundle','verify',str(bundle)],check=True,capture_output=True)
        add('source.bundle',bundle)
        (scratch/'source.patch').write_bytes(subprocess.check_output(['git','diff','--binary',BASE,'HEAD']))
        add('source.patch',scratch/'source.patch')
        (scratch/'README.md').write_text(f"""# 冷启动与初始快速收敛

本包提供固定需求曲线、每窗结算、种子、温度、检查点和采样协议。onset 对应 923/924 的前 16 个真实窗口。temperature 对应相同需求的完整 168 窗。no-cold 与 paired-queue/frozen 为 168 窗的恢复后自主联合评估。规则比较使用原始 Reward 和截止惩罚时延。

若包中有 full-168-window，该目录是 925/926 上已完整复核的 32 GS 对照。独立的中后期研究使用单独的运行证据。

源码基线 commit 为 {BASE}，本地研究版本为 {head}。在已有项目检出中导入本包及切换到独立研究分支：

```sh
git bundle verify /path/to/source.bundle
git fetch /path/to/source.bundle refs/heads/{BRANCH}:refs/heads/cold-onset-results
git switch cold-onset-results
```

在既有训练环境中，运行 `python -m research.DST_ZERO_FRONTIER.train --arm direct-matrix --windows 704 --seed 20261113 --root runs/results/cold_ablation_on --snapshots 0 32 64 176 368 704` 可复现保留冷启动的两种子先导中的第一个种子。显式添加 `--scheduler outcome-ranker`、指定独立输出目录可复现关闭组。`research.PAIRED_DISPATCH.onset` 的 record 和 evaluate 两个子命令复现每隔 8 GS 的细分对照。第一个参数为阶段，其他参数为 --root、--archive、--arm（cold/off）、--seed。--archive 为对应训练的输出根目录，每个检查点和原始 CSV 保有请求、模型及逐窗摘要。每种子单独运行。正式五种子训练另由研究者启动。
""",encoding='utf-8')
        add('README.md',scratch/'README.md')
        checks={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}
        args.output.parent.mkdir(exist_ok=True,parents=True)
        with ZipFile(args.output,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
            for name,path in files.items():z.write(path,name)
            z.writestr('SHA256.json',json.dumps(checks,indent=2))
        with ZipFile(args.output) as z:
            if z.testzip() or any(hashlib.sha256(z.read(k)).hexdigest()!=h for k,h in checks.items()):
                raise ValueError('Archive verification failed')
    print(len(checks),'verified files',flush=True)


if __name__=='__main__':
    main()
