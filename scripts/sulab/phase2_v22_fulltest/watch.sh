# 只读哨兵：watch.sh <仍在跑的名称...>；任一进程退出 / 服务连续不健康 / 45 分钟无新 turn 时打印原因并退出
. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
bad=0
while :; do
  for n in "$@"; do
    kill -0 $(cat $W/$n.pid) 2>/dev/null || { echo "EXIT $n"; tail -n 3 $LOGDIR/eval_$n.log | cut -c1-600; exit; }
    [ $(( $(date +%s) - $(stat -c %Y $LOGDIR/eval_$n.log) )) -gt 2700 ] && { echo "STALL $n"; exit; }
  done
  # 服务单线程，搜索期间 health 可能排队，故放宽超时并要求连续 5 次失败
  curl -fsS -m 30 $ENDPOINT/health >/dev/null 2>&1 && bad=0 || bad=$((bad+1))
  [ $bad -ge 5 ] && { echo "SERVICE UNHEALTHY"; tail -n 5 $LOGDIR/shopsim_v22_test_5202.log | cut -c1-300; exit; }
  sleep 60
done
