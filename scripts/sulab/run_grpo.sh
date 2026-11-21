#!/bin/bash
# T-014 两条路线（G8/K8/50）。老师 2026-11-21 授权：sulab 2 张卡训练、2 张卡评测，先跑 Direct；
# 学生同日同意 SFT-init 路径兼容由 Claude 修改（按配置文件 sha256 匹配基础模型）。
# 顺序：等 27B 诊断先占好卡 → 等一张卡剩余 ≥ 45 GiB（连续 3 次、间隔 5 分钟）启动 Direct
#       → 再等另一张卡同样空出后启动 SFT-init。每条路线单卡单进程、只启动一次，失败不重试。不调用 nvidia-smi。
# 用法：COMMIT=<短提交号> nohup setsid bash run_grpo.sh > run_grpo.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
CODE=$EVAL/code-grpo
DIAG=yanhongfei-shoprl-t010-diag
DIAG_LOG=$HOME/yanhongfei/shop-rl/run_27b_diagnostic.log
ENDPOINT=http://127.0.0.1:5100
SFT_RUN=$(dirname "$(dirname "$ADAPTER")")
run_id() { echo project-grpo-g8k8-u50-v1-$1-single_persona-seed1; }

for r in direct sft-init; do [ -e "$RUNS/$(run_id $r)" ] && { log "$RUNS/$(run_id $r) 已存在，不覆盖，退出"; exit 1; }; done
[ "$(git -C $CODE rev-parse --short HEAD)" = "${COMMIT:?}" ] || { log "code-grpo 不在 $COMMIT，退出"; exit 1; }

# 剩余显存最多、且不在排除列表（诊断卡、已用训练卡）里的卡
free_card() {
  timeout 120 $PY -c "
import torch,sys
cards=[(torch.cuda.mem_get_info(i)[0], 'GPU-'+str(torch.cuda.get_device_properties(i).uuid)) for i in range(torch.cuda.device_count())]
cards=[c for c in cards if c[1] not in sys.argv[1:]] or [(0,'')]
f,u=max(cards); print(u if f >= 45*2**30 else '')" "$@" 2>/dev/null
}
wait_card() {  # 结果写入全局变量 card；$@ 为额外排除的卡
  local streak=0 last="" prev="-" reason diag_card
  while [ "$streak" -lt 3 ]; do
    diag_card=$(docker inspect -f '{{range .HostConfig.DeviceRequests}}{{join .DeviceIDs ","}}{{end}}' $DIAG 2>/dev/null)
    card=$(free_card $diag_card "$@")
    if pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null; then reason="infomall 排队脚本仍在运行"
    elif [ -z "$diag_card" ] && ! grep -q "已删除容器" "$DIAG_LOG"; then reason="27B 诊断尚未占卡"
    elif [ -z "$card" ]; then reason="除诊断卡和已用训练卡外没有剩余 ≥ 45 GiB 的卡"
    elif [ -n "$last" ] && [ "$card" != "$last" ]; then reason="空闲卡变化，重新计数"
    else reason=""; fi
    if [ -z "$reason" ]; then streak=$((streak + 1)); last=$card; else streak=0; last=""; fi
    [ "$reason" != "$prev" ] && log "等待：${reason:-条件满足（$card）}"; prev=$reason
    [ "$streak" -lt 3 ] && sleep 300
  done
}
ensure_train_service() {  # 只用 CPU；两条路线共用（多会话）
  curl -s -m 5 $ENDPOINT/health | grep -q '"task_split":"train"' && return 0
  log "启动 TRAIN 环境服务 5100"
  PYTHONPATH=$CODE/src setsid nohup $SHOPRL_ENV_PYTHON -u $CODE/scripts/remote_teacher_env_service.py \
    --host 127.0.0.1 --port 5100 --task-split train --manifests $MANIFESTS \
    --source-fingerprint 2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b \
    >> $EVAL/logs/shop_env_train_5100_grpo.log 2>&1 < /dev/null &
  for i in $(seq 30); do curl -s -m 5 $ENDPOINT/health | grep -q '"task_split":"train"' && return 0; sleep 10; done
  return 1
}
launch() {  # $1 路线 $2 卡 $3... 额外参数；后台运行，退出时记日志
  local id; id=$(run_id $1)
  log "在 $2 启动 $id"
  ( cd $CODE && CUDA_VISIBLE_DEVICES=$2 WORLD_SIZE=1 PYTHONPATH=$CODE/src $PY -u scripts/train_grpo.py \
      --config configs/training/grpo_project_g8k8_u50_${1/-/_}.yaml --model-path $MODEL \
      --train-task-manifest $MANIFESTS/train_single_persona.json --endpoint $ENDPOINT \
      --output-dir $RUNS/$id "${@:3}" > $EVAL/logs/$id.log 2>&1
    log "$id 训练进程退出，状态 $?（日志 $EVAL/logs/$id.log）" ) &
}

wait_card
ensure_train_service || { log "TRAIN 服务未就绪，退出"; exit 1; }
direct_card=$card
launch direct $direct_card
wait_card $direct_card
launch sft-init $card --sft-run-dir $SFT_RUN --adapter-path $ADAPTER
wait
log "两条路线的训练进程都已退出"
