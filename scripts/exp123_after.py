"""Wait for the existing launcher process to exit, then report once. No polling."""
import argparse,ctypes,subprocess,sys,traceback
from pathlib import Path
from scripts.exp123_run import ROOT,DOC,read,write,now

def handoff(complete,error=None):
    a=read(ROOT/'learning_analysis.json') if (ROOT/'learning_analysis.json').exists() else {}
    lines=['# EXP123研究交接', '', '更新时间：'+now(), '',
        '**状态：'+('已完成预登记有界实验；自动汇总完成，研究结论仍需人工复核。' if complete else '实验或汇总未完成；不得将缺失结果当作验证通过。')+'**','',
        '本轮保留EXP116/EXP114全部原物理及EXP115/EXP122历史成果。只新增独立连续训练、D/T图价值与审计路径；没有启动7056GS或八场景扫描。','',
        '完整数学、输入、网络、信用、偏差和未来D/S接口见[架构设计](ARCHITECTURE.md)，预算与种子见[协议](PROTOCOL.md)。',
        'J0为独立价值编码器，J1共享编码器；D仍为92维原Actor，S仍为原阶段DDQN。闭环反馈已实现，但S目标尚未统一为系统Reward。896评分MILP接口只通过零GS合法性测试，未替换训练Actor。','',
        '执行提交：烟测及GS0为6be9db6d8c77e67f82212a55d16fffa009c33e18；正式训练及后续评价为dac111cbad7ba82fdf501ad89816afff9dc7968f。记录修订见[AUDIT_AMENDMENT_1.md](AUDIT_AMENDMENT_1.md)。','',
        '两组16GS烟测均通过，每组D/T各2、S128更新；KEEP候选参与D信用，后续动作使用新版本，完整状态恢复通过。正式训练前20项零GS测试通过。','',
        '本程序仅等待已存在的启动进程退出后汇总一次，不轮询训练、不重试失败、不追加物理预算。']
    if error:lines+=['','汇总错误：`'+error.replace('`','')+'`。查看`runs/results/EXP123/after_completion_error.txt`。']
    lines+=['','实际物理预算：`'+str(a.get('physical_budget',{}))+'`。','',
        '## 固定验证趋势（24评分GS，另1普通结算GS）','','|种子|组|训练GS|原Reward|完成E2E ms|惩罚E2E ms|P99 ms|费用|截尾|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in a.get('validation_trends',[]):
        for x in t['checkpoints']:
            lines.append(f"|{t['seed']}|{t['arm']}|{x['gs']}|{x['reward']:.6f}|{x['task_e2e']*1000:.6f}|{x['task_penalized']*1000:.6f}|{x['p99']*1000:.6f}|{x['total']:.6f}|{x['censored']}|")
    lines+=['','## 最终168GS独立测试','','|任务|原Reward|完成E2E ms|惩罚E2E ms|P99 ms|费用|截尾|','|---|---:|---:|---:|---:|---:|---:|']
    for n,x in a.get('evaluation_metrics',{}).items():
        if n.startswith('eval.test.'):
            lines.append(f"|{n}|{x['reward']:.6f}|{x['task_e2e']*1000:.6f}|{x['task_penalized']*1000:.6f}|{x['p99']*1000:.6f}|{x['total']:.6f}|{x['censored']}|")
    lines+=['','## 实际学习与结论边界','']
    for n,x in a.get('training',{}).items():lines.append('- '+n+'：`'+str(x.get('counts',{}))+'`。')
    lines+=['','需逐种子检查Reward/E2E是否共同改善，以及P99/截尾是否恶化，不能只看loss或平均费用。256GS不能证明最终收敛；不得自动晋级896维Actor或启动正式长训。J0/J1都没有对原EXP115作同预算架构消融，因此不能把所有变化都归因于共享编码器。',
        '新驱动在真实168GS终点纳入原end_replay产生的失败经验；原阶段奖励未变，但终末经验准入与旧EXP115路径不同，两组共同采用此规则。',
        '训练256GS为完整168GS世界加下一世界88GS，末期未结算Reward不补造；255个已评分训练点与最后未评分期明确区分。GS0/128/256固定验证不是168GS全轨迹学习趋势。独立测试只评价最终checkpoint，不选择模型。','',
        '## 图表、产物与复现','',
        '[全部原始图表](figures/INDEX.md)；[轻量分析](evidence/learning_analysis.json)；[本地产物与模型SHA索引](evidence/local_artifact_index.json)。完整原始日志、阶段行为、宏观前后图状态、Replay、模型和恢复状态保留在`runs/results/EXP123/`。','',
        '运行入口：`python -B -m scripts.exp123_run main`；暂停：`python -B -m scripts.exp123_run pause`；恢复：`python -B -m scripts.exp123_run resume`。已完成模型按SHA验证后跳过，失败不自动重跑。',
        '只重建结果：`python -B -m scripts.exp123_report --require-complete`；保护：`python -B -m scripts.exp123_finalize protect`；打包：`python -B -m scripts.exp123_finalize bundle`。',
        '下一位研究员先核对learning_analysis的complete/errors、protection_after及execution_seal身份，再评估本轮是否有跨种子的可信正面证据。自动汇总不能替代对负面结果的研究判断。']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main(pid):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.OpenProcess(0x00100000,0,pid)
    write(ROOT/'completion_handler.json',dict(at=now(),launcher_pid=pid,mode='one process-exit wait; no polling',status='waiting'))
    if handle:
        try:kernel.WaitForSingleObject(handle,0xFFFFFFFF)
        finally:kernel.CloseHandle(handle)
    try:
        subprocess.run([sys.executable,'-B','-m','scripts.exp123_report','--require-complete'],check=True)
        subprocess.run([sys.executable,'-B','-m','scripts.exp123_finalize','protect'],check=True)
        subprocess.run([sys.executable,'-B','-m','scripts.exp123_finalize','bundle'],check=True)
        handoff(True)
        write(ROOT/'completion_handler.json',dict(at=now(),launcher_pid=pid,status='completed',new_physical_GS=0,new_gradients=0))
    except BaseException as ex:
        (ROOT/'after_completion_error.txt').write_text(traceback.format_exc(),encoding='utf8')
        handoff(False,repr(ex));write(ROOT/'completion_handler.json',dict(at=now(),status='failed_no_retry',error=repr(ex)))
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);main(p.parse_args().pid)
