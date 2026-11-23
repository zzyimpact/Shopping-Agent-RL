#!/bin/bash
# T-014 中途观察（学生 2026-11-23 拍板）：GRPO 中间 checkpoint 在固定 128 题上各评一次，只看趋势，
# 不用来挑 checkpoint，论文只报第 50 步的最终模型。评测参数与 E0/E1/少样本的 fixed128 相同（code-sulab）。
# 每张卡一个评测，按 UUID 绑卡，共用 TEST 服务 5200；不调用 nvidia-smi。
# 用法：nohup setsid bash run_grpo_midevals.sh > run_grpo_midevals.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
cd "$CODE"
log() { echo "== $(date '+%F %T') $*"; }
COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict
        --manifest $MANIFESTS/eval_128_single_persona.json --fixed-128)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=(  # run 名|路线|checkpoint|卡
  "sulab-grpo-sft-init-ckpt26-128-single_persona-seed1|sft-init|checkpoint-26|GPU-2d78ded4-4e50-31ff-231b-051a940b8f05"
  "sulab-grpo-direct-ckpt14-128-single_persona-seed1|direct|checkpoint-14|GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5"
)

pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null && { log "infomall 排队脚本在运行，不占卡"; exit 1; }
if ! curl -s -m 5 127.0.0.1:5200/health | grep -q '"task_split":"test"'; then
  $HELPER scripts/eval_env.py start || { log "TEST 服务启动失败"; exit 1; }
fi

run_job() {
  local name route ckpt gpu; IFS='|' read -r name route ckpt gpu <<< "$1"
  local out=$RUNS/$name adapter=$RUNS/project-grpo-g8k8-u50-v1-$route-single_persona-seed1/checkpoints/$ckpt
  [ -f $adapter/trainer_state.json ] || { log "$name：$adapter 不完整"; return 1; }
  local free; free=$(CUDA_VISIBLE_DEVICES=$gpu timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)" 2>/dev/null)
  [ "${free:-0}" -ge 40 ] || { log "$name：卡 $gpu 剩余 ${free:-?} GiB，不跑"; return 1; }
  local resume=(); [ -f $out/eval/episodes.jsonl ] && resume=(--resume)
  log "开始 $name ${resume[*]}（$gpu，$adapter）"
  if CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/eval_policy.py "${resume[@]}" "${COMMON[@]}" --adapter $adapter \
       --output-dir $out > $EVAL/logs/$name.log 2>&1; then
    log "完成 $name: $(python3 -c "import json;s=json.load(open('$out/eval/summary.json'));print(s['complete'],{k:round(v,3) for k,v in s['metrics'].items()})")"
  else
    log "失败 $name（见 $EVAL/logs/$name.log 末尾）"
  fi
}
for j in "${JOBS[@]}"; do run_job "$j" & done
wait
log "全部结束"
