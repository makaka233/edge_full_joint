# EXP112 Seed17检查点保存修复

2026年12月3日12:40，Seed17完成DS.base.297（第298个8步回合）后，第二次发布pending检查点时发生Windows WinError 5。训练回合与梯度已完成，第一次pending文件可正常恢复。该错误是检查点文件替换失败，不是强化学习性能失败；造成短暂访问拒绝的具体占用程序尚未确定。

## 恢复依据

EXP107基础层在训练后保存完整学习状态，EXP112层增加用户及CPU统计后再次保存。现存完整结果去除后加的用户ID、用户轨迹哈希、CPU统计和执行修订字段后，序列化SHA256与第一次pending记录的结果哈希完全一致。原true_completed字段不删除。

恢复入口核对原协议、预登记随机场景、D/S/T参数及target指纹、优化器/Replay/RNG恢复、8步及8秒tail计费、D=1/S=64新增更新账本和请求级Reward/时延复算。核验通过后仅把pending状态及已完成任务加入last，不重采样、不重新执行梯度、不修改Seed13。

## 保存修复

仅EXP112启用新的原子保存，历史共享源码不变。模型及T完整物理快照都使用同目录唯一临时文件，写入、flush、fsync后进行原子替换。遇到可重试权限/共享访问错误，最多重试9次，总等待12.75秒；序列化仅一次，不调用训练。仍失败时保存原提交文件和新临时文件，并记录错误、停止，不无限重试。

零GS测试注入短暂及永久权限错误，核验恢复成功、重试次数上限、旧文件保护及失败临时文件保留。真实恢复核验以checkpoint_repair/recovery.json为准。原协议不改写，工程修订链在checkpoint_repair/revision.json登记。

```powershell
C:\tool\python\python.exe scripts/exp112_run.py --phase repair-checkpoint
C:\tool\python\python.exe scripts/exp112_run.py --phase resume
```

此修复不是新科学实验，不改变Reward、模型、场景、更新预算或26000 GS硬上限。仍须完成Seed17全部阶段与四场景评价，才能判断双种子研究验收。
