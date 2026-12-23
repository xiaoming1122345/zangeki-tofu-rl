// ============================================================
// 斩击豆腐 RL 训练接口注入代码
// 追加在原始 bundle 末尾（同一模块作用域内，可直接引用
// 内部变量：$、Se、lf、we、xp、yp、jp、Np、Sp、Tp、Op 等）
// ============================================================
;window.ZT = (() => {

  // ---------- 虚拟键盘 ----------
  // 完全复刻原版 Ip() 的输入语义：按住越久速度越快
  // lf(t) = min(4.5, 1.1 + t*34)，输入经 we() 量化（×2048 取整）
  const vk = { dir: 0, t: 0, acc: 0 };
  function vin() {
    if (vk.dir) { vk.t += 1 / 60; vk.acc += vk.dir * lf(vk.t) / 60; }
    else vk.t = 0;
    const out = we(vk.acc);       // 量化后的输入（与真人按键完全一致）
    vk.acc -= out / we(1);
    return out;
  }

  // ---------- 启动一局 ----------
  // 复刻 Zp() 的核心逻辑，跳过排行榜网络请求
  // seed 不传则随机；传固定值可复现对局（主厨 AI 用的是种子随机数）
  function start(seed, from) {
    seed = seed ?? (1 + Math.floor(Math.random() * 999999));
    $ = new Se(seed, from || 0);   // from>0 练习模式：从指定进度开始
    Op = []; yp = 0; jp = 0; Np.t = 0;
    xp = false;                   // 关键：不让 RAF 循环碰这局，步进全由我们驱动
    Sp = false; Tp = true;        // Tp=true 跳过结算画面逻辑
    vk.dir = 0; vk.t = 0; vk.acc = 0;
    return true;
  }

  // ---------- 推进一步 ----------
  // dir: -1 左 / 0 停 / +1 右
  // 返回 { events, done, win, left, tick, lost }
  function step(dir) {
    vk.dir = dir;
    const input = vin();
    const events = $.step(input);
    let lost = 0, done = false, win = false;
    for (const t of events) {
      if (t.type === 'land') lost += t.lost;        // 这一刀失去的百分比×100
      if (t.type === 'goal') { done = true; win = true; }
      if (t.type === 'soup') { done = true; }
    }
    return { events, done, win, left: $.left, tick: $.tick, lost };
  }

  // ---------- 原始状态快照 ----------
  // 特征工程在 Python/注入的特征函数里做，这里给最全的原始数据
  function raw() {
    const [lb, rb] = $.limits;
    return {
      x: $.x, goal: $.goal, left: $.left, tick: $.tick,
      zone: $.zone, over: $.over, won: $.won,
      lbound: lb, rbound: rb,
      spd: $.past.reduce((a, b) => a + b, 0) / $.past.length,
      poly: $.poly.map(p => [p[0], p[1]]),   // 豆腐横截面多边形顶点（被砍后变形）
      waves: $.waves.slice(0, 6).map(w => ({
        due: w.due, zone: w.zone, at: w.at, gap: w.gap != null ? w.gap : null,
        hidden: !!w.hidden, net: !!w.net, beat: !!w.beat,
        lines: w.lines.map(l => ({ nx: l.n[0], ny: l.n[1], d: l.d, deg: l.deg, hand: l.hand }))
      }))
    };
  }

  // ---------- 批量 rollout（训练核心加速点）----------
  // 在页面内一次性跑完整局，避免 CDP 逐步往返（慢 100 倍以上）
  // policy: {weights: 扁平数组, forward: 函数} —— 由 Python 注入策略网络
  // featureFn: 状态 -> 特征向量 的函数（可热更新）
  // 返回完整轨迹 {states, actions, rewards, dones, meta}
  function rollout(featureFn, policyForward, maxTicks, seed) {
    maxTicks = maxTicks || 3700;
    start(seed);
    const states = [], actions = [], rewards = [];
    let done = false, win = false, steps = 0;
    while (!done && steps < maxTicks) {
      const r = raw();
      if (r.over) break;
      const feat = featureFn(r);
      const act = policyForward(feat);          // 0/1/2
      const dir = act - 1;                       // 映射到 -1/0/+1
      const res = step(dir);
      // ---- 奖励塑形（与 docs/reversing.md 一致）----
      let rew = 0.002;                           // 存活小奖励
      if (res.lost) rew -= res.lost / 100;       // 被砍按损失扣分
      if (res.done) {
        if (res.win) rew += res.left / 10000;    // 胜利：剩余越多奖励越高
        else rew -= 1;                           // 死亡惩罚
      }
      states.push(feat); actions.push(act); rewards.push(rew);
      done = res.done; win = res.win; steps++;
      if (res.done) break;
    }
    return {
      states, actions, rewards,
      meta: { win, left: $.left, cm: $.cm, ticks: $.tick, hits: $.hits }
    };
  }

  return { start, step, raw, rollout, vin, ver: 1,
    renderOn() { Sp = true; },   // 打开 RAF 渲染（录像/观赏用）
    renderOff() { Sp = false; } };
})();
