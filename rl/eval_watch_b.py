# -*- coding: utf-8 -*-
# 贪心评估守护进程：每 2 分钟用最新 checkpoint 测胜率，结果写 eval_log.jsonl
import sys, time, json
sys.path.insert(0, '/home/ubuntu/repos/zangeki-tofu-rl/rl')
import numpy as np, torch, torch.nn as nn
from tofu_env import connect, TofuEnv, set_cdp; set_cdp(29230)

DIM, H, ACTS = 49, 64, 3

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(DIM, H); self.l2 = nn.Linear(H, H)
        self.pi = nn.Linear(H, ACTS); self.v = nn.Linear(H, 1)
    def forward(self, x):
        h = torch.tanh(self.l1(x)); h = torch.tanh(self.l2(h))
        return self.pi(h), self.v(h).squeeze(-1)

out = open('/home/ubuntu/repos/zangeki-tofu-rl/rl/ckptB/eval_log.jsonl', 'a')
while True:
    try:
        net = Policy()
        net.load_state_dict(torch.load('/home/ubuntu/repos/zangeki-tofu-rl/rl/ckptB/policy_latest.pt', map_location='cpu', weights_only=True))
        net.eval()
        W = TofuEnv.pack_weights(net.l1.weight, net.l1.bias, net.l2.weight, net.l2.bias, net.pi.weight, net.pi.bias)
        ws = connect(); env = TofuEnv(ws); env.inject_features('rl/js_features_v2.js')
        eps = env.rollout_batch(W, n_episodes=32, temp=0.05)
        ws.close()
        wins = sum(1 for e in eps if e['meta']['win'])
        cms = [e['meta']['cm'] for e in eps]
        lefts = [e['meta']['left'] / 100 for e in eps if e['meta']['win']]
        rec = {'ts': time.strftime('%H:%M:%S'), 'win32': wins,
               'cm_mean': round(float(np.mean(cms)), 1),
               'left_mean': round(float(np.mean(lefts)), 1) if lefts else 0,
               'left_max': round(float(max(lefts)), 1) if lefts else 0}
        out.write(json.dumps(rec) + '\n'); out.flush()
        print(rec, flush=True)
    except Exception as ex:
        print('eval err', str(ex)[:100], flush=True)
    time.sleep(120)
