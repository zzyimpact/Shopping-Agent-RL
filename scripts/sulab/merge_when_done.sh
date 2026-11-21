#!/bin/bash
# T-004：等主运行停在切点、分片跑完后，用 code-merge（含 T-015 修复）合并。只等待与合并，不启动、不停止任何评测。
# 每个模型独立判断：分片 summary complete=true，且主运行进程已退出、已完成题数 ≥ 切点。
# 任一进程已退出却未达标时记录失败并放弃该模型，不重启。
# 用法：nohup setsid bash merge_when_done.sh > merge_when_done.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
cd $EVAL/code-merge
declare -A CUT=([sft]=860 [base]=823) DONE=()
log "开始等待（code-merge $(git log --oneline -1 | cut -c1-7)）"
while [ ${#DONE[@]} -lt 2 ]; do
  for n in sft base; do
    [ -n "${DONE[$n]:-}" ] && continue
    main=$RUNS/sulab-$n-full-single_persona-seed1 shard=$main-from${CUT[$n]}
    main_alive=$(pgrep -f "eval_policy.py.*--output-dir $main\$")
    shard_alive=$(pgrep -f "eval_policy.py.*--output-dir $shard\$")
    main_rows=$(wc -l < $main/eval/episodes.jsonl)
    shard_done=$(python3 -c "import json;print(json.load(open('$shard/eval/summary.json'))['complete'])" 2>/dev/null)
    if [ -z "$shard_alive" ] && [ "$shard_done" != True ]; then
      log "$n 分片进程已退出但未完成，放弃合并（见 $EVAL/logs/sulab-$n-full-from${CUT[$n]}.log）"; DONE[$n]=failed
    elif [ -z "$main_alive" ] && [ "$main_rows" -lt "${CUT[$n]}" ]; then
      log "$n 主运行已退出但只完成 $main_rows 题（< ${CUT[$n]}），放弃合并"; DONE[$n]=failed
    elif [ -z "$main_alive" ] && [ "$shard_done" = True ]; then
      log "$n 两段都已完成（主运行 $main_rows 题），开始合并"
      if $PY scripts/merge_eval_shards.py --output-dir $main-merged $main $shard; then DONE[$n]=merged
      else log "$n 合并失败"; DONE[$n]=failed; fi
    fi
  done
  [ ${#DONE[@]} -lt 2 ] && sleep 600
done
log "结束：sft=${DONE[sft]} base=${DONE[base]}"
