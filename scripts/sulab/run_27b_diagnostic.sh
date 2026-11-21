#!/bin/bash
# T-010 诊断：27B 放宽 max_new_tokens=1024，固定 128 题（不进正式表）。
# 等到无 infomall 脚本、无 GPU 容器、且有一张卡剩余 ≥ 40 GiB（连续 3 次、间隔 5 分钟），
# 在该卡上起 vLLM（与正式 27B 运行参数相同），评测结束后删除容器。不调用 nvidia-smi。
# 用法：nohup setsid bash run_27b_diagnostic.sh > run_27b_diagnostic.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
NAME=yanhongfei-shoprl-t010-diag
M=models--Qwen--Qwen3.8-27B-FP8/snapshots/017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
OUT=$RUNS/sulab-qwen38-27b-fp8-128-tokens1024-diagnostic
CONFIG=$HOME/yanhongfei/shop-rl/eval_27b_tokens_diagnostic.yaml   # 仓库 configs/training/ 的副本

free_card() {
  timeout 120 $PY -c "
import torch
cards=[(torch.cuda.mem_get_info(i)[0], 'GPU-'+str(torch.cuda.get_device_properties(i).uuid)) for i in range(torch.cuda.device_count())]
f,u=max(cards); print(u if f >= 40*2**30 else '')" 2>/dev/null
}
streak=0
while [ "$streak" -lt 3 ]; do
  card=$(free_card)
  if pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null; then reason="infomall 排队脚本仍在运行"
  elif [ "$(for c in $(docker ps -q); do docker inspect $c --format '{{json .HostConfig.DeviceRequests}}'; done | grep -c gpu)" != 0 ]; then reason="有 GPU 容器在运行"
  elif [ -z "$card" ]; then reason="没有剩余 ≥ 40 GiB 的卡"
  else reason=""; fi
  if [ -z "$reason" ]; then streak=$((streak + 1)); else streak=0; fi
  [ "$reason" != "${prev:-}" ] && log "等待：${reason:-条件满足（$card）}"; prev=$reason
  [ "$streak" -lt 3 ] && sleep 300
done

log "在 $card 启动 vLLM"
trap 'docker rm -f $NAME >/dev/null 2>&1; log "已删除容器 $NAME"' EXIT
docker run -d --name $NAME --gpus "\"device=$card\"" -v $HOME/.cache/huggingface:/root/.cache/huggingface:ro \
  -p 127.0.0.1:8791:8000 --shm-size 16g -e HF_HUB_OFFLINE=1 vllm/vllm-openai:latest \
  --model /root/.cache/huggingface/hub/$M --served-model-name qwen38-27b-fp8 \
  --max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 8 >/dev/null || exit 1
for i in $(seq 60); do curl -s -m 5 127.0.0.1:8791/v1/models | grep -q qwen38 && break; sleep 20; done
curl -s -m 5 127.0.0.1:8791/v1/models | grep -q qwen38 || { log "vLLM 未就绪"; exit 1; }
cd $EVAL/code-t010
resume=(); [ -f "$OUT/eval/episodes.jsonl" ] && resume=(--resume)
log "开始诊断评测 ${resume[*]}"
CUDA_VISIBLE_DEVICES="" $PY -u scripts/eval_policy.py "${resume[@]}" --config $CONFIG --scenario single_persona \
  --model-path $HOME/.cache/huggingface/hub/$M --endpoint http://127.0.0.1:5200 --seed 1 --reward strict \
  --manifest $MANIFESTS/eval_128_single_persona.json --policy-endpoint http://127.0.0.1:8791 \
  --served-model qwen38-27b-fp8 --output-dir $OUT > $EVAL/logs/sulab-qwen38-27b-tokens1024-diagnostic.log 2>&1 \
  && log "完成 $(python3 -c "import json;s=json.load(open('$OUT/eval/summary.json'));print(s['complete'],{k:round(v,3) for k,v in s['metrics'].items()})")" \
  || log "诊断评测失败（见 $EVAL/logs/sulab-qwen38-27b-tokens1024-diagnostic.log）"
