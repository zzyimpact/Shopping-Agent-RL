#!/bin/bash
# WP02 §4 重放试点驱动：串行、单会话、仅 CPU。
source ~/yanhongfei/shop-rl/shoprl_env.sh
export CUDA_VISIBLE_DEVICES=""
D=~/yanhongfei/shop-rl/replay-pilot-20261201
cd $D
log() { echo "== $(date '+%F %T %z') $*"; }
log "precheck"
ss -ltn | grep -q ':5200 ' && { log "5200 已被占用，退出"; exit 1; }
pgrep -af "eval_policy|remote_teacher_env_service" | grep -v pgrep && { log "存在评测/服务进程，退出"; exit 1; }
ls $EVAL/run/
start_ok=0
for i in 1 2 3; do
  log "eval_env.py start 尝试 $i"
  if (cd $CODE && $HELPER scripts/eval_env.py start); then start_ok=1; break; fi
  sleep 5
done
[ $start_ok = 1 ] || { log "启动失败"; exit 1; }
cat $EVAL/run/shop_env_test_5200.pid
R="$PY -u replay_episodes.py run --tokenizer $MODEL --out $D/replay_output.jsonl"
log "cold: D#506 作为服务启动后第一题"
$R --tag cold --input inputs/input_D_cold.jsonl
log "warm: D 全部 36 题"
$R --tag main --input inputs/input_D.jsonl
log "history: E0 E1 E3 抽样"
$R --tag main --input inputs/input_E0.jsonl inputs/input_E1.jsonl inputs/input_E3.jsonl
log "replay done; health:"
curl -s -m 5 127.0.0.1:5200/health; echo
log "stop"
(cd $CODE && $HELPER scripts/eval_env.py stop)
log "after stop"
curl -s -m 5 127.0.0.1:5200/health || echo "health 不可达"
ls -la $EVAL/run/
log "END"
