#!/bin/bash
# T-005 数据量消融（学生 2026-11-23 拍板：在 sulab 两张评测卡上跑，冻结门禁子集通道 --ack-frozen T-005）。
# 每张卡一个子集：等该卡上的中途评测结束、剩余 ≥ 45 GiB（连续 3 次、间隔 5 分钟），
# 用 code-sft（固定提交，COMMIT= 指定）单卡训练，超参数与 E1 完全相同；训练完成后用 code-sulab 评固定 128 题。
# 每步只跑一次，失败不重试。不调用 nvidia-smi。
# 用法：COMMIT=<短提交号> nohup setsid bash run_sft_ablation.sh > run_sft_ablation.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
SFT_CODE=$EVAL/code-sft
[ "$(git -C $SFT_CODE rev-parse --short HEAD)" = "${COMMIT:?}" ] || { log "code-sft 不在 $COMMIT，退出"; exit 1; }
D=data/sft_frozen/single_persona_budgeted_v1
ADMISSION=$RUNS/sft-gpu-admission-single-persona-32k-trainmode-v1/sft_gpu_admission.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=(  # 子集|卡
  "frac050|GPU-2d78ded4-4e50-31ff-231b-051a940b8f05"
  "frac025|GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5"
)

wait_card() {
  local streak=0 free
  while [ $streak -lt 3 ]; do
    free=$(CUDA_VISIBLE_DEVICES=$1 timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)" 2>/dev/null)
    if [ "${free:-0}" -ge 45 ] && ! pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null; then
      streak=$((streak + 1)); else streak=0; fi
    [ $streak -lt 3 ] && sleep 300
  done
}

run_job() {
  local frac=${1%%|*} gpu=${1#*|}
  local n=${frac#frac}
  local train=$RUNS/sulab-sft-single-persona-$frac-32k-4epochs-v1 eval=$RUNS/e1-sft$n-128-single_persona-seed1
  log "$frac 等卡 $gpu"; wait_card $gpu
  if [ ! -f $train/checkpoints/final/adapter_config.json ]; then
    log "$frac 开始训练（$gpu）→ $train"
    (cd $SFT_CODE && CUDA_VISIBLE_DEVICES=$gpu WORLD_SIZE=1 PYTHONPATH=$SFT_CODE/src $PY -u scripts/train_sft.py \
       --config configs/experiments/single_persona_sft.yaml --context-cap 32768 --gpu-admission-report $ADMISSION \
       --model-path $MODEL --selection-manifest $D/subsets/single_persona_budgeted_v1-$frac/selection_manifest.json \
       --accepted-root data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/accepted \
       --train-task-manifest $MANIFESTS/train_single_persona.json --output-dir $train \
       > $EVAL/logs/$(basename $train).log 2>&1 < /dev/null) \
      || { log "$frac 训练失败（见 $EVAL/logs/$(basename $train).log）"; return 1; }
    log "$frac 训练完成"
  fi
  if ! curl -s -m 5 127.0.0.1:5200/health | grep -q '"task_split":"test"'; then
    (cd $CODE && $HELPER scripts/eval_env.py start) || { log "TEST 服务启动失败"; return 1; }
  fi
  local resume=(); [ -f $eval/eval/episodes.jsonl ] && resume=(--resume)
  log "$frac 开始评测 ${resume[*]} → $eval"
  (cd $CODE && CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/eval_policy.py "${resume[@]}" \
     --config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL" \
     --endpoint http://127.0.0.1:5200 --seed 1 --reward strict \
     --manifest $MANIFESTS/eval_128_single_persona.json --fixed-128 \
     --adapter $train/checkpoints/final --output-dir $eval > $EVAL/logs/$(basename $eval).log 2>&1 < /dev/null) \
    && log "$frac 评测完成: $(python3 -c "import json;s=json.load(open('$eval/eval/summary.json'));print(s['complete'],{k:round(v,3) for k,v in s['metrics'].items()})")" \
    || log "$frac 评测失败（见 $EVAL/logs/$(basename $eval).log）"
}
for j in "${JOBS[@]}"; do run_job "$j" & done
wait
log "全部结束"
