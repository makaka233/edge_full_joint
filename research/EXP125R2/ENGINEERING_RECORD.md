# EXP125R2启动前工程记录

首次封存路径 runs/results/EXP125R2/value_replay/protocol.json 已保留。随后执行进程在读取封存JSON时，ARMS的Python tuple与JSON list比较不等，正确阻断运行，但属于序列化比较错误。该次没有读取训练行、没有模型更新、没有物理GS。

修复仅将协议注册arms显式转换list，并改独立运行路径为runs/results/EXP125R2/value_replay_v2。数学方案、数据、种子、优化次数、样本呈现数与门槛全部不变。旧封存证据不覆盖。此修复在任何四组结果产生前实施。
