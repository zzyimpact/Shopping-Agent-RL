#!/bin/bash
# T-014 看守：老师 2026-11-22 授权“崩了自动续跑”。每分钟检查两条 GRPO 路线；
# 训练进程已退出、未产出 final，且原因是 TRAIN 环境服务故障（日志含 endpoint unavailable，或服务已不健康）时：
# 重启 TRAIN 服务 5100，在原卡上用原命令加 --resume-from-checkpoint <最近的完整 checkpoint> 续跑。
# 其他原因（OOM、NaN 等）不续跑，只记日志。每条路线最多续跑 3 次。还没有 checkpoint 时，
# 把崩溃的目录改名保留（-crashed-<时间>），在原目录从头重跑（同样计入 3 次）。不调用 nvidia-smi。
# 保存间隔（学生 2026-11-22 要求）：仍按每 10 步保存的进程，在 checkpoint-10 完整写出 1 分钟后停下，
# 从 checkpoint-10 加 --save-steps 2 续跑（不计入 3 次）；之后所有续跑都带 --save-steps 2。
# 重启看守时计数从 0 开始。
# 用法：COMMIT=<短提交号> [MAX_RESUMES=6] nohup setsid bash grpo_watchdog.sh > grpo_watchdog.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
CODE=$EVAL/code-grpo
ENDPOINT=http://127.0.0.1:5100
SFT_RUN=$(dirname "$(dirname "$ADAPTER")")
MAX_RESUMES=${MAX_RESUMES:-3}   # 2026-11-23 起以 MAX_RESUMES=6 重启看守（环境服务约一天崩一次）
SAVE_STEPS=2 SWITCH_AT=10
declare -A CARD=([direct]=GPU-e2b6567f-cc9e-b745-298e-56ed60a80e2b [sft-init]=GPU-9833282e-b27a-4fec-7907-5ac6f2318c3f)
declare -A EXTRA=([direct]="--save-steps $SAVE_STEPS" [sft-init]="--save-steps $SAVE_STEPS --sft-run-dir $SFT_RUN --adapter-path $ADAPTER")
declare -A TRIES=([direct]=0 [sft-init]=0) DONE=()
run_id() { echo project-grpo-g8k8-u50-v1-$1-single_persona-seed1; }
[ "$(git -C $CODE rev-parse --short HEAD)" = "${COMMIT:?}" ] || { log "code-grpo 不在 $COMMIT，退出"; exit 1; }

healthy() { curl -s -m 5 $ENDPOINT/health | grep -q '"task_split":"train"'; }
ensure_train_service() {
  healthy && return 0
  local old; old=$(pgrep -u "$(id -un)" -f "remote_teacher_env_service.py.*--port 5100")
  [ -n "$old" ] && { log "TRAIN 服务 $old 不健康，结束它"; kill $old; sleep 5; }
  log "启动 TRAIN 环境服务 5100"
  PYTHONPATH=$CODE/src setsid nohup $SHOPRL_ENV_PYTHON -u $CODE/scripts/remote_teacher_env_service.py \
    --host 127.0.0.1 --port 5100 --task-split train --manifests $MANIFESTS \
    --source-fingerprint 2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b \
    >> $EVAL/logs/shop_env_train_5100_grpo.log 2>&1 < /dev/null &
  for i in $(seq 30); do healthy && return 0; sleep 10; done
  return 1
}
card_free_gib() {
  CUDA_VISIBLE_DEVICES=$1 timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)" 2>/dev/null
}
latest_checkpoint() {  # 有 trainer_state.json 的最大 checkpoint-N
  ls -d $1/checkpoints/checkpoint-* 2>/dev/null | sort -V -r | while read c; do
    [ -f $c/trainer_state.json ] && { echo $c; break; }; done
}

launch() {  # $1 路线，其余为续跑参数
  local r=$1 out=$RUNS/$(run_id $1); shift
  ( cd $CODE && CUDA_VISIBLE_DEVICES=${CARD[$r]} WORLD_SIZE=1 PYTHONPATH=$CODE/src setsid $PY -u scripts/train_grpo.py \
      --config configs/training/grpo_project_g8k8_u50_${r/-/_}.yaml --model-path $MODEL \
      --train-task-manifest $MANIFESTS/train_single_persona.json --endpoint $ENDPOINT \
      --output-dir $out ${EXTRA[$r]} "$@" >> $EVAL/logs/$(run_id $r).log 2>&1 < /dev/null & )
}
switch_save_steps() {  # 进程还在按旧间隔保存、且 checkpoint-10 已写完时，停下并改间隔续跑
  local r=$1 pid=$2 out=$RUNS/$(run_id $1) state
  state=$out/checkpoints/checkpoint-$SWITCH_AT/trainer_state.json
  tr '\0' ' ' < /proc/$pid/cmdline | grep -q -- "--save-steps $SAVE_STEPS" && return 0
  [ -f $state ] && [ $(( $(date +%s) - $(stat -c %Y $state) )) -ge 60 ] || return 0
  log "$r checkpoint-$SWITCH_AT 已写完，停下进程 $pid，改为每 $SAVE_STEPS 步保存"
  kill -TERM $pid
  for i in $(seq 24); do kill -0 $pid 2>/dev/null || break; sleep 5; done
  kill -0 $pid 2>/dev/null && { log "$r 进程 2 分钟未退出，SIGKILL"; kill -KILL $pid; sleep 5; }
  launch $r --resume-from-checkpoint $(dirname $state)
  log "$r 已从 checkpoint-$SWITCH_AT 续跑（--save-steps $SAVE_STEPS）"
  sleep 30
}

log "开始看守（code-grpo $COMMIT，checkpoint-$SWITCH_AT 后改为每 $SAVE_STEPS 步保存）"
while [ ${#DONE[@]} -lt 2 ]; do
  for r in direct sft-init; do
    [ -n "${DONE[$r]:-}" ] && continue
    id=$(run_id $r) out=$RUNS/$(run_id $r) lf=$EVAL/logs/$(run_id $r).log
    pid=$(pgrep -f "train_grpo.py.*--output-dir $out( |\$)" | head -1)
    [ -n "$pid" ] && { switch_save_steps $r $pid; continue; }
    if [ -f $out/checkpoints/final/adapter_config.json ]; then log "$r 已完成（final 已导出）"; DONE[$r]=finished; continue; fi
    if ! tail -c 20000 $lf | grep -q "endpoint unavailable" && healthy; then
      log "$r 训练进程已退出，不是 TRAIN 服务故障，不续跑（见 $lf 末尾）"; DONE[$r]=stopped; continue
    fi
    if [ "${TRIES[$r]}" -ge $MAX_RESUMES ]; then log "$r 已续跑 $MAX_RESUMES 次，不再续跑"; DONE[$r]=gave_up; continue; fi
    ensure_train_service || { log "TRAIN 服务启动失败，下一分钟再试"; continue; }
    free=$(card_free_gib ${CARD[$r]})
    [ "${free:-0}" -ge 45 ] || { log "$r 原卡 ${CARD[$r]} 剩余 ${free:-?} GiB，暂不续跑"; continue; }
    TRIES[$r]=$((TRIES[$r] + 1))
    ckpt=$(latest_checkpoint $out) resume=()
    if [ -n "$ckpt" ]; then
      resume=(--resume-from-checkpoint $ckpt); log "$r 第 ${TRIES[$r]} 次续跑，从 $(basename $ckpt)"
    else
      moved=$out-crashed-$(date +%Y%m%d-%H%M); mv $out $moved
      log "$r 还没有 checkpoint，原目录改名为 $(basename $moved)，第 ${TRIES[$r]} 次从头重跑"
    fi
    launch $r "${resume[@]}"
    sleep 30
  done
  [ ${#DONE[@]} -lt 2 ] && sleep 60
done
log "结束：direct=${DONE[direct]} sft-init=${DONE[sft-init]}"
