#!/bin/bash
# WP02 §4 全量重放驱动（E0/E1/E3 merged 全部 1343×3 题）：串行、单会话、仅 CPU，可断点续跑。
# 安全停下：touch full/STOP（当前题完成后退出并停服务）。墙钟上限 MAX_HOURS。
source ~/yanhongfei/shop-rl/shoprl_env.sh
export CUDA_VISIBLE_DEVICES=""
D=~/yanhongfei/shop-rl/replay-pilot-20261201
F=$D/full
cd $D
MAX_HOURS=${MAX_HOURS:-6}
DEADLINE=$(( $(date +%s) + MAX_HOURS*3600 ))
log() { echo "== $(date '+%F %T %z') $*"; }
PIDFILE=$EVAL/run/shop_env_test_5200.pid
declare -A SRC=([E0]=sulab-base-full-single_persona-seed1-merged [E1]=sulab-sft-full-single_persona-seed1-merged [E3]=sulab-grpo-sft-init-final-full-single_persona-seed1-merged)

kill_owned() {  # stop 被拒时：核对 pidfile 的 pid/starttime/argv 后 SIGTERM，并删除 pidfile
  [ -f $PIDFILE ] || return 0
  $HELPER - "$PIDFILE" "$SHOPRL_ENV_PYTHON" <<'PY'
import json, os, signal, sys, time
from pathlib import Path
pf = Path(sys.argv[1]); saved = json.loads(pf.read_text())
proc = Path(f"/proc/{saved['pid']}")
if not proc.exists():
    pf.unlink(); print("pidfile 进程已不存在，删除 pidfile"); sys.exit(0)
argv = [a.decode() for a in (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
start = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
if start != saved["starttime"] or argv != saved["argv"] or argv[0] != sys.argv[2] or "--port" not in argv or argv[argv.index("--port") + 1] != "5200":
    print("身份不符，不发信号"); sys.exit(1)
os.kill(saved["pid"], signal.SIGTERM)
for _ in range(20):
    if not proc.exists(): break
    time.sleep(0.5)
pf.unlink(); print(f"SIGTERM 已发送给 {saved['pid']}，pidfile 已删除")
PY
}
start_service() {
  local i
  for i in 1 2 3 4 5; do
    for j in $(seq 36); do ss -tan | grep -q ":5200 " || break; sleep 5; done  # 等崩溃遗留的 TIME_WAIT 释放端口
    log "eval_env.py start 尝试 $i"
    (cd $CODE && $HELPER scripts/eval_env.py start) && { cat $PIDFILE; return 0; }
    sleep 5
  done
  return 1
}
stop_service() {
  log "stop"
  (cd $CODE && $HELPER scripts/eval_env.py stop) || { log "stop 被拒，按 pidfile 核对后终止"; kill_owned; }
  curl -s -m 5 127.0.0.1:5200/health >/dev/null && log "警告：health 仍可达" || log "health 不可达"
  [ -f $PIDFILE ] && log "警告：pidfile 仍存在" || log "5200 pidfile 已删除"
  ls -la $EVAL/run/
}

log "precheck"
ss -ltn | grep -q ':5200 ' && { log "5200 已被占用，退出"; exit 1; }
pgrep -af "eval_policy|remote_teacher_env_service" | grep -v pgrep && { log "存在评测/服务进程，退出"; exit 1; }
[ -f $PIDFILE ] && { log "存在 5200 pidfile，退出"; exit 1; }
mkdir -p $F/inputs
for r in E0 E1 E3; do
  [ -s $F/inputs/input_$r.jsonl ] || $PY replay_episodes.py prepare --all --label $r \
      --eval-dir $RUNS/${SRC[$r]}/eval --out $F/inputs/input_$r.jsonl | cut -c1-200
done
sha256sum $RUNS/{${SRC[E0]},${SRC[E1]},${SRC[E3]}}/eval/{episodes,responses}.jsonl
start_service || { log "启动失败"; exit 1; }
trap 'stop_service; log "END"' EXIT
restarts=0; stopped=0
for r in E0 E1 E3; do
  while true; do
    if [ $(date +%s) -ge $DEADLINE ]; then log "到达墙钟上限，安全停下"; stopped=1; break; fi
    log "replay $r（续跑，已完成 $(grep -c . $F/replay_$r.jsonl 2>/dev/null || echo 0) 题）"
    $PY -u replay_episodes.py run --tokenizer $MODEL --tag main --stop-file $F/STOP \
        --input $F/inputs/input_$r.jsonl --out $F/replay_$r.jsonl > $F/progress_$r.log 2>&1
    rc=$?
    tail -2 $F/progress_$r.log | cut -c1-300
    if [ $rc = 0 ]; then log "$r 完成"; break; fi
    if [ $rc = 4 ]; then log "检测到 STOP 文件，安全停下（断点：$(grep -c . $F/replay_$r.jsonl) 题）"; stopped=1; break; fi
    if [ $rc = 3 ] && [ $restarts -lt 10 ]; then
      restarts=$((restarts+1)); log "服务掉线，第 $restarts 次重启"
      (cd $CODE && $HELPER scripts/eval_env.py stop) || kill_owned
      start_service || { log "重启失败"; stopped=1; break; }
      continue
    fi
    log "$r 异常退出 rc=$rc，停下"; stopped=1; break
  done
  [ $stopped = 1 ] && break
done
for r in E0 E1 E3; do echo "$r $(grep -c . $F/replay_$r.jsonl 2>/dev/null)"; done
