# 斩击豆腐 RL

用强化学习打《斬撃豆腐》（Kumao 的病毒式网页游戏，2026-12-19 发布）——扮演案板上的豆腐，左右闪躲主厨的刀光，撑 60 秒走到主厨面前，按剩余百分比计分。

## 核心思路

**不用像素，直接读游戏内部状态。** 游戏全部逻辑在客户端 JS 里（vite 单文件 bundle），逆向后发现仿真器 `Se` 类与渲染完全解耦：

- `$.step(input)` 是纯逻辑推进，本地镜像里能跑 **8.8 万 tick/秒**（实时的 1500 倍）
- 斩击的预警线就是 `waves[].lines` 线方程——喂给网络的数据和人眼看到的是**同一份**，只是精确到小数
- 奖励是"天生的"：被砍扣的分 = 刀线切割豆腐多边形**真实削掉的面积比**，终局奖励 = 排行榜成绩本身

## 架构：推理在页面，训练在 GPU

```
┌─ Chrome 标签页 ×7（每页独立渲染进程，真并行）──────────┐
│  补丁镜像: window.ZT 暴露 start/step/raw               │
│  注入: ZTF.feat 特征提取 + ZTP MLP 前向 (tanh,逐位一致) │
│  一局 rollout 页面内跑完 (~10ms)，轨迹压缩回传          │
└──────────────┬───────────────────────────────────────┘
               │ CDP websocket（每局仅 2 次往返）
┌──────────────▼───────────────────────────────────────┐
│  Python PPO: GAE + clip，PyTorch on Tesla T4          │
│  更新完权重发回页面，循环                                │
└──────────────────────────────────────────────────────┘
```

## 复现的关键坑（都修了）

1. **JS/ PyTorch 前向不一致**：输出层索引写错导致 JS 端 logits 全 NaN，行为策略是垃圾——训练数据全废。**教训：先数值对齐再训练**（`max diff 4e-8` 验证）
2. **逐帧随机探索 = 原地抽搐**：随机动作每帧换向，豆腐净位移≈0。修：frame-skip 5（12Hz 决策，接近人类反应）+ 干净躲闪正奖励
3. **隐形刀公平性**：zone3 起有 invisible slash，人类只能看持刀手猜——特征里 hidden 波的位置信息抹零

## 文件

```
docs/reversing.md     逆向工程笔记（游戏机制/输入语义/命中判定/主厨AI）
mirror/               打了 RL 补丁的本地镜像（python3 -m http.server 8378）
tools/zt_inject.js    注入 bundle 的 ZT API（中文注释）
rl/js_features.js     特征提取 + JS 端 MLP 前向（可热更新）
rl/js_spectate.js     观赏模式：策略驱动真实键盘事件玩渲染版
rl/tofu_env.py        CDP 环境驱动
rl/train_ppo.py       PPO 训练（多标签并行采样）
```

## 运行

```bash
cd mirror && python3 -m http.server 8378 &
google-chrome http://localhost:8378/index.html   # 多开几个标签页提速
python3 rl/train_ppo.py --iters 3000 --eps-per-batch 64 --workers 8
```

## 状态/动作/奖励映射

详见 docs/reversing.md 第七节。简述：29 维观测（豆腐运动学 9 + 最近 4 刀 × 5）→ 3 动作（左/停/右，复刻原版按键加速语义）→ 奖励 = 存活 0.002/tick + 躲闪 +0.3/刀 - 削掉面积比 - 死亡 1 + 胜利剩余比。
