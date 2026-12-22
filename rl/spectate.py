# -*- coding: utf-8 -*-
"""
观赏模式启动器：让训练好的策略在带渲染的游戏界面里实时游玩
原理：js_spectate.js 把策略动作翻译成真实键盘事件，游戏原版输入路径接管
用法: python3 rl/spectate.py [checkpoint]
"""
import json
import sys
import urllib.request

import torch
import websocket

sys.path.insert(0, 'rl')
from tofu_env import TofuEnv

TAB_ID_PREFIX = sys.argv[1] if len(sys.argv) > 1 else None
CKPT = 'rl/checkpoints/policy_latest.pt'


def find_spectate_tab():
    """找观赏用标签页：标题为 localhost 之外、不在训练池的那个（最后开的）
    简单起见用列表里第一个不在训练的——按打开顺序最后一个镜像标签"""
    tabs = json.load(urllib.request.urlopen('http://localhost:29229/json'))
    cand = [x for x in tabs if '8378' in x.get('url', '') and x.get('title') == '斬撃豆腐']
    # 训练池是先开的 7 个，观赏页是最后开的：按 id 排序没法区分，用排除法还不如手动指定
    return cand


def main():
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
    # 加载权重
    DIM, H, ACTS = 29, 64, 3
    import torch.nn as nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(DIM, H)
            self.l2 = nn.Linear(H, H)
            self.pi = nn.Linear(H, ACTS)
            self.v = nn.Linear(H, 1)

    net = Policy()
    net.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True))
    net.eval()
    W = TofuEnv.pack_weights(net.l1.weight, net.l1.bias, net.l2.weight, net.l2.bias,
                             net.pi.weight, net.pi.bias)

    tabs = find_spectate_tab()
    print('候选标签:', len(tabs))
    # 逐个探测：训练标签页 __ztrain=true，观赏页不是——选不是的那个
    t = None
    for c in tabs:
        ws2 = websocket.create_connection(c['webSocketDebuggerUrl'], timeout=30, suppress_origin=True)
        e2 = TofuEnv(ws2)
        try:
            if not e2.ev('window.__ztrain===true'):
                t = c
                ws = ws2
                break
        except Exception:
            pass
        ws2.close()
    if t is None:
        raise RuntimeError('没找到空闲标签页（都是训练中的）')
    ws = websocket.create_connection(t['webSocketDebuggerUrl'], timeout=30, suppress_origin=True)
    env = TofuEnv(ws)

    # 注入特征/前向/观赏控制
    env.ev(open('rl/js_features.js', encoding='utf-8').read())
    env.ev(open('rl/js_spectate.js', encoding='utf-8').read())
    # 观赏页不能处于训练模式（要 RAF 正常驱动游戏）
    env.ev('window.__ztrain=false; 1')

    # 点"はじめる"开始游戏（真实按钮点击，走原版启动流程）
    r = env.ev('''(()=>{
      const b=[...document.querySelectorAll('button')].find(x=>x.textContent.trim()==='はじめる');
      if(b){b.click();return 'clicked'}return 'notfound:'+document.body.dataset.view
    })()''')
    print('start button:', r)

    import time
    time.sleep(4)   # 等启动流程（含排行榜超时 fallback）
    # 启动 AI 接管
    print('spectate:', env.ev('ZTS.start(%s)' % json.dumps(W)))
    print('观赏模式运行中——看桌面上的浏览器，AI 正在实时游玩。Ctrl+C 停止')


if __name__ == '__main__':
    main()
