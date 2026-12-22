# 冠军权重冻结档案

## 标记规则
champ_<实验>_phase2-start_<时间戳>.pt —— 第二阶段（完整度优先 e²ˣ）启动时的基线权重

## 实验配置对照（phase2）
- A: 8worker lr1e-3 utilk2.0 K5 dim49 线性基线+指数效用
- B: 6worker lr1e-3 utilk2.0 death2.5 ent0.002 dim49
- E: 6worker lr1e-3 utilk2.0 death2.5 ent0.002 K3 curr prog dim61(形状特征)

## 基线成绩（phase1 结束 / phase2 启动时 eval）
- A: 23-24/32 胜率, left_mean 17.5%
- B: 19-22/32 胜率, left_mean 15.8-19.3%
- E: 18-21/32 胜率, left_mean 17.1%（学习斜率最陡）
