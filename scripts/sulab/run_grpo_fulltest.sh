#!/bin/bash
# T-014 最终模型完整测试集（学生 2026-11-23 拍板）：两条 GRPO 路线训练完成、导出 checkpoints/final 后，
# 在各自空出的训练卡上跑 single_persona 完整测试集（1343 题），评测参数与 E0/E1 完整测试集相同：
# 主运行用 code-sulab（同 E0/E1 主运行），分片用 code-shard（--start-index，同 E0/E1 分片），合并用 code-merge。
# 提速：Direct 主运行开始后，若 SFT-init 的完整测试集已结束、它的卡空着，就把 Direct 剩余题的后一半放到那张卡上做分片；
# 主运行到达分片起点即停（SIGTERM，已完成的题已逐行写入），合并时丢弃越界题。
# TEST 服务故障（日志含 endpoint unavailable 或服务不健康）时重启服务并 --resume，每个评测最多续跑 MAX_RESUMES 次；
# 其他原因的失败不续跑。启动前确认卡剩余 ≥ 40 GiB（连续 3 次、间隔 1 分钟）、无 infomall 排队脚本与 GPU 容器。
# 不调用 nvidia-smi；按 UUID 绑卡。可重复启动（已有结果的评测用 --resume，已合并的跳过）。
# 用法：nohup setsid bash run_grpo_fulltest.sh > run_grpo_fulltest.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
MAX_RESUMES=${MAX_RESUMES:-6}
TOTAL=1343
declare -A CARD=([direct]=GPU-e2b6567f-cc9e-b745-298e-56ed60a80e2b [sft-init]=GPU-9833282e-b27a-4fec-7907-5ac6f2318c3f)
COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict --manifest $MANIFESTS/test_single_persona.json)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

train_dir() { echo $RUNS/project-grpo-g8k8-u50-v1-$1-single_persona-seed1; }
eval_dir() { echo $RUNS/sulab-grpo-$1-final-full-single_persona-seed1; }
rows() { [ -f $1/eval/episodes.jsonl ] && wc -l < $1/eval/episodes.jsonl || echo 0; }
complete() { python3 -c "import json,sys;sys.exit(0 if json.load(open('$1/eval/summary.json'))['complete'] else 1)" 2>/dev/null; }
healthy() { curl -s -m 5 127.0.0.1:5200/health | grep -q '"task_split":"test"'; }
free_gib() { CUDA_VISIBLE_DEVICES=$1 timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)" 2>/dev/null; }
card_ok() {  # 卡剩余 ≥ 40 GiB，且没有 infomall 排队脚本与 GPU 容器
  local f n; f=$(free_gib $1)
  [ "${f:-0}" -ge 40 ] || return 1
  pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null && return 1
  n=$(gpu_containers) && [ "$n" = 0 ]
}
ensure_test() {
  healthy && return 0
  log "TEST 服务不健康，重启"
  (cd $CODE && $HELPER scripts/eval_env.py start) || return 1
  healthy
}

declare -A PID=() TRIES=() STATE=() STREAK=() CUT=() SHARD=()
# STATE：主运行 main:<路线>、分片 shard:<路线>；pending / running / done / failed
launch() {  # $1 任务键  $2 卡  $3 代码目录  $4 输出目录  其余为额外参数
  local key=$1 gpu=$2 code=$3 out=$4; shift 4
  local old; old=$(pgrep -f "eval_policy.py.*--output-dir $out( |\$)" | head -1)
  if [ -n "$old" ]; then log "$key 已有评测进程 $old 在跑，接管"; PID[$key]=$old STATE[$key]=running; return; fi
  local resume=(); [ -f $out/eval/episodes.jsonl ] && resume=(--resume)
  local adapter=$(train_dir ${key#*:})/checkpoints/final
  log "开始 $key ${resume[*]} $*（$gpu，$out）"
  ( cd $code && CUDA_VISIBLE_DEVICES=$gpu exec $PY -u scripts/eval_policy.py "${resume[@]}" "${COMMON[@]}" \
      --adapter $adapter --output-dir $out "$@" >> $EVAL/logs/$(basename $out).log 2>&1 < /dev/null ) &
  PID[$key]=$! STATE[$key]=running
}
infra_failure() { tail -c 20000 $EVAL/logs/$(basename $1).log | grep -q "endpoint unavailable" || ! healthy; }

for r in sft-init direct; do
  STATE[main:$r]=pending TRIES[main:$r]=0 TRIES[shard:$r]=0 STREAK[$r]=0
  [ -d $(eval_dir $r)-merged ] && { STATE[main:$r]=merged; log "$r 已合并，跳过"; }
  # 重启脚本时沿用已有分片
  s=$(ls -d $(eval_dir $r)-from* 2>/dev/null | head -1)
  [ -n "$s" ] && [ "${STATE[main:$r]}" != merged ] && { CUT[$r]=${s##*-from}; SHARD[$r]=$s; STATE[shard:$r]=pending; }
done

log "开始（MAX_RESUMES=$MAX_RESUMES）"
while true; do
  for r in sft-init direct; do
    main=$(eval_dir $r) key=main:$r
    [ "${STATE[$key]}" = merged ] || [ "${STATE[$key]}" = failed ] && continue

    # 1. 等训练完成、卡空出，启动主运行（或接着跑已有的主运行）
    if [ "${STATE[$key]}" = pending ]; then
      if complete $main || { [ -n "${CUT[$r]:-}" ] && [ "$(rows $main)" -ge "${CUT[$r]}" ]; }; then STATE[$key]=done
      elif [ -f $(train_dir $r)/checkpoints/final/adapter_config.json ] \
           && ! pgrep -f "train_grpo.py.*--output-dir $(train_dir $r)( |\$)" >/dev/null \
           && card_ok ${CARD[$r]}; then
        STREAK[$r]=$(( STREAK[$r] + 1 ))
        if [ "${STREAK[$r]}" -ge 3 ]; then
          ensure_test || { log "TEST 服务启动失败，下一分钟再试"; continue; }
          launch $key ${CARD[$r]} $CODE $main
        fi
      else STREAK[$r]=0; fi
    fi

    # 2. 分片：只给 Direct 用，SFT-init 的完整测试集结束、它的卡空着时
    if [ $r = direct ] && [ "${STATE[$key]}" = running ] && [ -z "${CUT[$r]:-}" ] \
       && { [ "${STATE[main:sft-init]}" = merged ] || [ "${STATE[main:sft-init]}" = failed ]; } \
       && card_ok ${CARD[sft-init]}; then
      done_rows=$(rows $main)
      if [ $(( TOTAL - done_rows )) -ge 200 ]; then
        CUT[$r]=$(( done_rows + (TOTAL - done_rows) / 2 + 20 ))  # 主运行在分片启动前还会多做几题
        SHARD[$r]=$main-from${CUT[$r]}
        log "$r 主运行已完成 $done_rows 题，后段 [${CUT[$r]}, $TOTAL) 放到 ${CARD[sft-init]} 做分片"
        launch shard:$r ${CARD[sft-init]} $EVAL/code-shard ${SHARD[$r]} --start-index ${CUT[$r]}
      else CUT[$r]=none; fi
    fi
    if [ "${STATE[shard:$r]:-}" = pending ] && complete ${SHARD[$r]}; then STATE[shard:$r]=done; fi
    if [ "${STATE[shard:$r]:-}" = pending ] && [ "${STATE[$key]}" != pending ]; then
      ensure_test && launch shard:$r ${CARD[sft-init]} $EVAL/code-shard ${SHARD[$r]} --start-index ${CUT[$r]}
    fi

    # 3. 检查运行中的评测：到切点就停；退出后判断完成、续跑或放弃
    for k in $key shard:$r; do
      [ "${STATE[$k]:-}" = running ] || continue
      out=$main; [ $k = shard:$r ] && out=${SHARD[$r]}
      cut=${CUT[$r]:-none}
      if kill -0 ${PID[$k]} 2>/dev/null; then
        if [ $k = $key ] && [ "$cut" != none ] && [ "$(rows $out)" -ge "$cut" ]; then
          log "$k 已到分片起点 $cut（$(rows $out) 题），SIGTERM ${PID[$k]}"
          kill -TERM ${PID[$k]}
          for _ in $(seq 60); do kill -0 ${PID[$k]} 2>/dev/null || break; sleep 5; done
          kill -0 ${PID[$k]} 2>/dev/null && kill -KILL ${PID[$k]}
          STATE[$k]=done
        fi
        continue
      fi
      wait ${PID[$k]} 2>/dev/null  # 接管的进程不是子进程，wait 立即返回
      if complete $out || { [ $k = $key ] && [ "$cut" != none ] && [ "$(rows $out)" -ge "$cut" ]; }; then
        log "$k 完成（$(rows $out) 题）"; STATE[$k]=done
      elif [ "${TRIES[$k]}" -lt $MAX_RESUMES ] && infra_failure $out; then
        TRIES[$k]=$(( TRIES[$k] + 1 ))
        log "$k 因 TEST 服务故障中断（$(rows $out) 题），第 ${TRIES[$k]} 次续跑"
        ensure_test || { log "TEST 服务启动失败，下一分钟再试"; TRIES[$k]=$(( TRIES[$k] - 1 )); STATE[$k]=retry; continue; }
        gpu=${CARD[$r]} code=$CODE extra=()
        [ $k = shard:$r ] && { gpu=${CARD[sft-init]} code=$EVAL/code-shard extra=(--start-index ${CUT[$r]}); }
        launch $k $gpu $code $out "${extra[@]}"
      else
        log "$k 失败且不续跑（$(rows $out) 题，见 $EVAL/logs/$(basename $out).log 末尾）"; STATE[$k]=failed
      fi
    done
    for k in $key shard:$r; do  # 上一轮 TEST 服务没起来的，这一轮再试
      [ "${STATE[$k]:-}" = retry ] || continue
      out=$main gpu=${CARD[$r]} code=$CODE extra=()
      [ $k = shard:$r ] && { out=${SHARD[$r]} gpu=${CARD[sft-init]} code=$EVAL/code-shard extra=(--start-index ${CUT[$r]}); }
      ensure_test && { TRIES[$k]=$(( TRIES[$k] + 1 )); launch $k $gpu $code $out "${extra[@]}"; }
    done

    # 4. 合并（只有主运行时也合并，产出统一的 -merged 目录与 merge.json）
    if [ "${STATE[$key]}" = done ] && { [ -z "${STATE[shard:$r]:-}" ] || [ "${STATE[shard:$r]}" = done ]; }; then
      parts=($main); [ -n "${SHARD[$r]:-}" ] && parts+=(${SHARD[$r]})
      log "$r 合并 ${parts[*]##*/}"
      if (cd $EVAL/code-merge && $PY scripts/merge_eval_shards.py --output-dir $main-merged "${parts[@]}"); then
        STATE[$key]=merged
        log "$r 完成: $(python3 -c "import json;s=json.load(open('$main-merged/eval/summary.json'));print(s['complete'],s['episodes'],{k:round(v,3) for k,v in s['metrics'].items()})")"
      else log "$r 合并失败"; STATE[$key]=failed; fi
    elif [ "${STATE[shard:$r]:-}" = failed ] && [ "${STATE[$key]}" = done ]; then
      log "$r 分片失败，主运行已停在切点，放弃合并"; STATE[$key]=failed
    fi
  done
  finished=1
  for r in sft-init direct; do case ${STATE[main:$r]} in merged|failed) ;; *) finished=0 ;; esac; done
  [ $finished = 1 ] && break
  sleep 60
done
log "全部结束：sft-init=${STATE[main:sft-init]} direct=${STATE[main:direct]}"
