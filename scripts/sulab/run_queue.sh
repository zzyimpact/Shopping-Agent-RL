#!/bin/bash
# sulab 评测队列（T-004）：等 infomall 的排队脚本全部结束、没有 GPU 容器、且至少一张卡剩余 ≥ NEED_GIB
# （连续 3 次、间隔 5 分钟），然后把各评测任务分到不同的空闲卡上并行跑（卡比任务少时同卡依次跑），
# 按 UUID 绑卡，共用一个 TEST 服务。遵守 sulab 约定：不调用 nvidia-smi。
# 已完成的任务跳过，中断的任务用 --resume 续跑；可重复启动。
# 用法：nohup bash run_queue.sh > run_queue.log 2>&1 &
set -u
NEED_GIB=${NEED_GIB:-40}
CHECKS=${CHECKS:-3}   # 连续满足条件的检查次数（间隔 5 分钟）
source ~/yanhongfei/shop-rl/shoprl_env.sh
cd "$CODE"
log() { echo "== $(date '+%F %T') $*"; }

infomall_busy() { pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null; }
gpu_containers() {  # 与 infomall 的 others() 同一判据：任何申请了 GPU 的容器
  for c in $(docker ps -q); do docker inspect "$c" --format '{{json .HostConfig.DeviceRequests}}'; done | grep -c gpu
}
free_cards() {  # 输出剩余 ≥ NEED_GIB 的卡的 UUID，按剩余显存从多到少
  timeout 120 $PY -c "
import torch
cards=[(torch.cuda.mem_get_info(i)[0], 'GPU-'+str(torch.cuda.get_device_properties(i).uuid)) for i in range(torch.cuda.device_count())]
print(' '.join(u for f,u in sorted(cards, reverse=True) if f >= $NEED_GIB * 2**30))" 2>/dev/null
}
wait_for_cards() {
  local streak=0 reason cards
  while true; do
    cards=$(free_cards)
    if infomall_busy; then reason="infomall 排队脚本仍在运行"
    elif [ "$(gpu_containers)" != 0 ]; then reason="有 GPU 容器在运行"
    elif [ -z "$cards" ]; then reason="没有剩余 ≥ ${NEED_GIB} GiB 的卡"
    else reason=""
    fi
    if [ -z "$reason" ]; then streak=$((streak + 1)); else streak=0; fi
    [ "$streak" -ge "$CHECKS" ] && { CARDS=($cards); return; }
    [ -n "$reason" ] && [ "$reason" != "${prev_reason:-}" ] && log "等待：$reason"
    prev_reason=$reason
    sleep 300
  done
}

log "开始等卡（每张需要 ${NEED_GIB} GiB）"
wait_for_cards
log "可用的卡：${CARDS[*]}"

COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict)
JOBS=(
  "sulab-sft-full-single_persona-seed1|--manifest $MANIFESTS/test_single_persona.json --adapter $ADAPTER"
  "sulab-base-full-single_persona-seed1|--manifest $MANIFESTS/test_single_persona.json"
  "sulab-fewshot2-128-single_persona-seed1|--manifest $MANIFESTS/eval_128_single_persona.json --fixed-128 --few-shot-data $FEWSHOT_DATA --few-shot-k 2"
)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$HELPER scripts/eval_env.py start || { log "QUEUE FAILED: TEST 服务启动失败"; exit 1; }
trap '$HELPER scripts/eval_env.py stop' EXIT

run_job() {  # 在当前 CUDA_VISIBLE_DEVICES 上跑一个评测任务
  local name=${1%%|*} args=${1#*|}
  local out=$RUNS/$name
  if [ -f "$out/eval/summary.json" ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$out/eval/summary.json'))['complete'] else 1)"; then
    log "跳过已完成 $name"; return 0
  fi
  local resume=(); [ -f "$out/eval/episodes.jsonl" ] && resume=(--resume)
  log "开始 $name ${resume[*]}（$CUDA_VISIBLE_DEVICES）"
  # shellcheck disable=SC2086
  if $PY -u scripts/eval_policy.py "${resume[@]}" "${COMMON[@]}" $args --output-dir "$out" > "$EVAL/logs/$name.log" 2>&1; then
    log "完成 $name: $(python3 -c "import json;s=json.load(open('$out/eval/summary.json'));print({k:round(v,3) for k,v in s['metrics'].items()})")"
  else
    log "JOB FAILED $name（见 $EVAL/logs/$name.log 末尾）"; tail -5 "$EVAL/logs/$name.log"; return 1
  fi
}

# 第 i 个任务分到第 i mod 卡数 张卡；同一张卡上的任务依次跑，不同卡并行。
for c in "${!CARDS[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES=${CARDS[$c]}
    for j in "${!JOBS[@]}"; do
      [ $((j % ${#CARDS[@]})) -eq "$c" ] && { run_job "${JOBS[$j]}" || exit 1; }
    done
  ) &
done
wait
log "QUEUE DONE"
