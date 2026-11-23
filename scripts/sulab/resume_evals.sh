#!/bin/bash
# T-004 续跑：TEST 服务 5200 于 2026-11-22 01:13 JVM 崩溃（SIGSEGV），四段评测同时中断。
# 老师授权的 2 张评测卡上，每张卡一个模型：先续跑主运行，再续跑分片，两段都完成后用 code-merge 合并。
# 注意：run_shards.sh 的切点监视进程在崩溃后已不在，本脚本不会在切点停下主运行（2026-11-22 18:18 手动 SIGTERM）；
# 主运行越过切点的题合并时丢弃。
# 身份不变：主运行用 code-sulab，分片用 code-shard，均 --resume。
# 用法：nohup setsid bash resume_evals.sh > resume_evals.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict --manifest $MANIFESTS/test_single_persona.json)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if ! curl -s -m 5 127.0.0.1:5200/health | grep -q '"task_split":"test"'; then
  (cd $CODE && $HELPER scripts/eval_env.py start) || { log "TEST 服务启动失败"; exit 1; }
fi
log "TEST 服务就绪"

complete() { python3 -c "import json,sys;sys.exit(0 if json.load(open('$1/eval/summary.json'))['complete'] else 1)" 2>/dev/null; }
model() {  # 名称 切点 UUID 额外参数...
  local n=$1 cut=$2 gpu=$3; shift 3
  local main=$RUNS/sulab-$n-full-single_persona-seed1 shard=$RUNS/sulab-$n-full-single_persona-seed1-from$cut
  export CUDA_VISIBLE_DEVICES=$gpu
  if [ "$(wc -l < $main/eval/episodes.jsonl)" -lt "$cut" ]; then
    log "$n 续跑主运行（$(wc -l < $main/eval/episodes.jsonl) / $cut，$gpu）"
    (cd $CODE && $PY -u scripts/eval_policy.py --resume "${COMMON[@]}" "$@" --output-dir $main >> $EVAL/logs/sulab-$n-full-single_persona-seed1.log 2>&1)
    log "$n 主运行退出（状态 $?，$(wc -l < $main/eval/episodes.jsonl) 题）"
  fi
  [ "$(wc -l < $main/eval/episodes.jsonl)" -ge "$cut" ] || { log "$n 主运行未到切点，停止"; return 1; }
  if ! complete $shard; then
    log "$n 续跑分片（$(wc -l < $shard/eval/episodes.jsonl) / $((1343 - cut))）"
    (cd $EVAL/code-shard && $PY -u scripts/eval_policy.py --resume "${COMMON[@]}" "$@" --start-index $cut \
       --output-dir $shard >> $EVAL/logs/sulab-$n-full-from$cut.log 2>&1)
    log "$n 分片退出（状态 $?）"
  fi
  complete $shard || { log "$n 分片未完成，停止"; return 1; }
  log "$n 合并"
  (cd $EVAL/code-merge && $PY scripts/merge_eval_shards.py --output-dir $main-merged $main $shard) || log "$n 合并失败"
}
model sft 860 GPU-2d78ded4-4e50-31ff-231b-051a940b8f05 --adapter "$ADAPTER" &
model base 823 GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5 &
wait
log "全部结束"
