#!/bin/bash
# T-014 Direct 路线（G8/K8/50，init=base）。老师 2026-11-21 授权：sulab 2 张卡训练、2 张卡评测，先跑 Direct。
# 等 27B 诊断先占好它的卡（容器在跑或已结束），再等另一张卡剩余 ≥ 45 GiB（连续 3 次、间隔 5 分钟）后单卡启动。
# 只启动一次：失败不重试、不自动续跑；也不启动 SFT-init 路线。不调用 nvidia-smi。
# 用法：nohup setsid bash run_grpo_direct.sh > run_grpo_direct.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
CODE=$EVAL/code-grpo                       # 固定在 7ebcdc6（T-014 交接提交）
RUN=project-grpo-g8k8-u50-v1-direct-single_persona-seed1
OUT=$RUNS/$RUN
DIAG=yanhongfei-shoprl-t010-diag
DIAG_LOG=$HOME/yanhongfei/shop-rl/run_27b_diagnostic.log
ENDPOINT=http://127.0.0.1:5100

[ -e "$OUT" ] && { log "$OUT 已存在，不覆盖，退出"; exit 1; }
[ "$(git -C $CODE rev-parse --short HEAD)" = 7ebcdc6 ] || { log "code-grpo 不在 7ebcdc6，退出"; exit 1; }

# 等卡：返回剩余显存最多、且不是 27B 诊断所用的卡
free_card() {
  local exclude=$1
  timeout 120 $PY -c "
import torch
cards=[(torch.cuda.mem_get_info(i)[0], 'GPU-'+str(torch.cuda.get_device_properties(i).uuid)) for i in range(torch.cuda.device_count())]
cards=[c for c in cards if c[1] != '$exclude']
f,u=max(cards); print(u if f >= 45*2**30 else '')" 2>/dev/null
}
streak=0 last=""
while [ "$streak" -lt 3 ]; do
  diag_card=$(docker inspect -f '{{range .HostConfig.DeviceRequests}}{{join .DeviceIDs ","}}{{end}}' $DIAG 2>/dev/null)
  card=$(free_card "$diag_card")
  if pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null; then reason="infomall 排队脚本仍在运行"
  elif [ -z "$diag_card" ] && ! grep -q "已删除容器" "$DIAG_LOG"; then reason="27B 诊断尚未占卡"
  elif [ -z "$card" ]; then reason="除诊断卡外没有剩余 ≥ 45 GiB 的卡"
  elif [ -n "$last" ] && [ "$card" != "$last" ]; then reason="空闲卡变化，重新计数"
  else reason=""; fi
  if [ -z "$reason" ]; then streak=$((streak + 1)); last=$card; else streak=0; last=""; fi
  [ "$reason" != "${prev:-}" ] && log "等待：${reason:-条件满足（$card）}"; prev=$reason
  [ "$streak" -lt 3 ] && sleep 300
done

# TRAIN 环境服务（只用 CPU）：已健康就复用，否则启动；SFT-init 路线以后可共用（多会话）
if ! curl -s -m 5 $ENDPOINT/health | grep -q '"task_split":"train"'; then
  log "启动 TRAIN 环境服务 5100"
  PYTHONPATH=$CODE/src setsid nohup $SHOPRL_ENV_PYTHON -u $CODE/scripts/remote_teacher_env_service.py \
    --host 127.0.0.1 --port 5100 --task-split train --manifests $MANIFESTS \
    --source-fingerprint 2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b \
    >> $EVAL/logs/shop_env_train_5100_grpo.log 2>&1 < /dev/null &
  for i in $(seq 30); do curl -s -m 5 $ENDPOINT/health | grep -q '"status":"ok"' && break; sleep 10; done
fi
curl -s -m 5 $ENDPOINT/health | grep -q '"task_split":"train"' || { log "TRAIN 服务未就绪，退出"; exit 1; }

log "在 $card 启动 $RUN"
cd $CODE
CUDA_VISIBLE_DEVICES=$card WORLD_SIZE=1 PYTHONPATH=$CODE/src $PY -u scripts/train_grpo.py \
  --config configs/training/grpo_project_g8k8_u50_direct.yaml --model-path $MODEL \
  --train-task-manifest $MANIFESTS/train_single_persona.json --endpoint $ENDPOINT \
  --output-dir $OUT > $EVAL/logs/$RUN.log 2>&1
log "训练进程退出，状态 $?（日志 $EVAL/logs/$RUN.log）"
