// ============================================================
// 观赏模式：策略网络实操真实渲染画面
// 原理：训练好的权重做前向，动作翻译成**真实键盘事件**
// （keydown/keyup ArrowLeft/ArrowRight）——游戏原版输入路径
// 零改动接管，等于 AI 在"真的用手玩"
// 用法：页面里 eval 本文件，然后 ZTS.start(weightsFlat)
// ============================================================
window.ZTS = (() => {
  let timer = null, net = null, curKey = 0;

  // 发送真实键盘事件（游戏的 keydown/keyup 监听在 window 上）
  function press(dir) {
    if (dir === curKey) return;
    if (curKey !== 0) {
      window.dispatchEvent(new KeyboardEvent('keyup',
        { key: curKey < 0 ? 'ArrowLeft' : 'ArrowRight' }));
    }
    if (dir !== 0) {
      window.dispatchEvent(new KeyboardEvent('keydown',
        { key: dir < 0 ? 'ArrowLeft' : 'ArrowRight' }));
    }
    curKey = dir;
  }

  let counter = 0;
  function tick() {
    // 游戏不在运行中就不动（比如在标题页/结算页）
    const r = ZT.raw();
    if (!r || r.over) { press(0); return; }
    // 与训练一致的 frame-skip：每个动作持续 5 帧（12Hz 决策）
    if (counter % (window.ZTSK || 5) === 0) {   // frame-skip 与训练一致（E组用K=3）
      const feat = ZTF.feat(r);
      const z = ZTP.logits(net, feat);
      // 观赏时用 argmax（贪心），展示策略的真实水平
      const act = z.indexOf(Math.max(...z));
      press(act - 1);
    }
    counter++;
  }

  // weightsFlat: 与训练时相同的扁平权重
  function start(weightsFlat) {
    net = ZTP.make(weightsFlat);
    if (timer) clearInterval(timer);
    // 每 16ms 决策一次（≈60fps，和游戏 tick 同频）
    timer = setInterval(tick, 16);
    return '观赏模式已启动';
  }

  function stop() {
    if (timer) clearInterval(timer);
    timer = null; press(0);
    return '已停止';
  }

  return { start, stop };
})();
