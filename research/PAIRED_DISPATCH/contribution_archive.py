"""Package matched component swaps and environment verification with complete input manifests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED,ZipFile
from .archive import BASE,BRANCH


def pack(root,old,output):
    files={}
    def take(name,path):
        if path.is_file():
            files[name]=path
        else:raise FileNotFoundError(path)
    def scan(path,prefix,globs):
        for glob in globs:
            for f in path.glob(glob):
                if f.is_file():take(prefix+'/'+f.relative_to(path).as_posix(),f)
    for folder in ('environment_floor','training_reference','ds_attribution','joint_factorial','rule_factorial',
                   'executed_placements','variation_seen','variation','contribution_report'):
        home=root/folder
        if folder!='contribution_report' and not (home/'verification.json').exists() and not (home/'verified.json').exists():
            raise RuntimeError(f'Unverified study {folder}')
        scan(home,folder,['*.csv','*.json','*.png','*.md','*.html','late/*/summary.json','late/*/windows.csv'])
    controls = {
        'deployment_control704': 'verification.json',
        'deployment_fixed_curve': 'keep_curve_verification.json',
        'deployment_bottleneck': 'native_local_space_verification.json',
        'placement_location': 'verification.json',
        'demand_structure': 'summary.json',
        'placement_certificate': 'verification.json',
    }
    for folder,receipt in controls.items():
        home=root/folder
        if not (home/receipt).is_file():
            raise RuntimeError(f'Missing receipt {folder}/{receipt}')
        scan(home,folder,['**/*.csv','**/*.json','*.md','*.png'])
    for name in ('control_verification.json','primary_comparison.json','variation_archive_verification.json'):
        take('study-receipts/'+name,root/name)
    scan(root/'opportunity','dynamic_rule',['train/*/*/summary.json','train/*/*/windows.csv','blind/*/*/summary.json',
                                          'blind/*/*/windows.csv','blind/*/*/decisions.json','selection.json'])
    scan(root/'variation_repeat','repeat',['**/summary.json','**/windows.csv','*.json'])
    scan(root/'opportunity','dynamic_rule',['physical_runs.csv','blind_minus_selected_static.csv','verification.json','registration.json'])
    scan(old/'early','early-swaps',['*.json'])
    for case in ('923','924','925','926'):
        path=(old/'bounds' if case in ('923','924') else root/'bounds')/(case+'.csv')
        take('test-physical-ceilings/'+case+'.csv',path)
        for seed in (20261113,20261117):
            for gs in (0,32,64,176,368,704):
                d=root/'frozen'/f'native_{seed}_{gs}_{case}'
                scan(d,'original-frozen/'+d.name,['summary.json','windows.csv'])
        d=root/'frozen'/f'cap10.5_20261113_0_{case}'
        scan(d,'original-frozen/'+d.name,['summary.json','windows.csv'])
    for seed in (20261113,20261117):
        for gs in (0,32,64,176,368,704):
            for ext in ('pt','json'):
                f=old/'native'/'snapshots'/str(seed)/f'{gs}.{ext}'
                take(f'models/{seed}/{f.name}',f)
        home=old/'native/training/workers/paired'/str(seed)
        scan(home,'native-training/'+str(seed),['native.jsonl','timing.0.jsonl','timing.1.jsonl','finished.json'])
    for path in ('verification.json','algorithm_locked.json','restart_cycle17.json','restart_comparison.json',
                 'no_cold13_restart_verification.json','no_cold17_resume_verification.json'):
        if (root/path).is_file():take('study-receipts/'+path,root/path)
    if (root/'report'/'pilot_decisions.json').exists():
        scan(root/'report','pilot-comparison',['pilot_decisions.json','late_paired_contrasts.csv'])
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        src=tmp/'source.bundle'
        subprocess.run(['git','bundle','create',str(src),BRANCH,'^'+BASE],check=True)
        subprocess.run(['git','bundle','verify',str(src)],capture_output=True,check=True)
        take('source.bundle',src)
        patch=tmp/'source.patch'
        patch.write_bytes(subprocess.check_output(['git','diff','--binary',BASE,'HEAD']))
        take(patch.name,patch)
        readme=tmp/'README.md'
        head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        readme.write_text(f"""# 部署、调度与环境波动验证

源码 {head}，Git bundle 依赖已有项目 commit {BASE}。在项目检出中可使用 git bundle verify source.bundle，随后从本包的 refs/heads/{BRANCH} 导入独立分支。

joint_factorial/all_cells.csv 收录 32→704 GS 三模块完整八组合；three_factor_shapley.csv 对六种替换顺序取平均。ds_attribution/early_shapley.csv 为 0→32 GS 的两模块归因，T 冻结决策函数的等价性记录在该目录。八个早期交叉摘要保留原始轨迹指纹和汇总，旧的交叉单元没有导出逐窗动作记录。晚期 24 项混合策略的完整窗口保存在两个 late 子目录中。对角的原始训练策略与物理规则存放在 original-frozen。

rule_factorial/factorial.csv 是 32 GS 模型对零训练物理部署与调度的交叉实验。training_reference/matched_T_training_and_rule.csv 对应原 T 训练轨迹与固定可行规则的连续同请求对照。environment_floor/training_windows_with_exogenous_floor.csv 有两种子从 33 到 704 GS 的全部训练结算、原始时延下界、费用、动作与请求签名。variation 目录提供四条评价需求上的冻结波动统计。测试流与训练流分开保留；168 个时间窗并非 168 个独立训练种子。

deployment_control704 与 deployment_fixed_curve 在同一个强物理 S 下重新运行冻结 D。deployment_bottleneck 检查硬件可行空间与增加副本后的实际净收益。placement_location 比较同费、同副本数的空间布局，placement_certificate 比较同一费用上限下两种部署的吞吐能力。demand_structure 包含实际需求空间分布与单请求路径覆盖。contribution_report/learned_placement_curve.csv 保存部署专项曲线。部署实验均保留初始费用和持有费用。

资料可在项目环境中使用 research.PAIRED_DISPATCH.environment_floor、training_reference、ds_attribution、joint_factorial、rule_factorial、variation 和 contribution_report 复算。对已有项目检出，在基线 {BASE} 上应用 source.patch（或导入 source.bundle），使用项目的 Python 环境，运行以下命令可直接校验压缩包并重建中文报告和四幅图。OUT 取一个空目录。

```shell
python -m research.PAIRED_DISPATCH.contribution_reproduce --archive ds-environment-evidence.zip --output OUT
```

包中有已测 0、32、64、176、368、704 GS 原生模型。要用新的原生冷启动联合检查点复做部署专评，模型目录需采用 snapshots/种子/步数.pt 布局，并提供冻结物理规则的原始基线。deployment_control704 --help 描述了运行入口。SHA256.json 记录包内文件校验码。
""",encoding='utf-8')
        take('README.md',readme)
        manifest={k:sha256(v.read_bytes()).hexdigest() for k,v in files.items()}
        with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
            for k,f in files.items():z.write(f,k)
            z.writestr('SHA256.json',json.dumps(manifest,indent=2))
        with ZipFile(output) as z:
            assert z.testzip() is None and all(sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
        print(len(files),'verified files',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path);p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();pack(a.root.resolve(),a.archive.resolve(),a.output.resolve())
