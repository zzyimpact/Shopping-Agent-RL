#!/bin/bash
# 完整测试集队列（学生 2026-11-23 拍板方案 B）：SFT-50 / SFT-25（T-005）与两条 GRPO 最终模型（T-014）
# 在 single_persona 完整测试集（1343 题）上评测，参数与 E0/E1 完整测试集相同。
# - 每个模型先在自己的卡上从第 0 题跑主运行（code-sulab，同 E0/E1 主运行）：SFT-50 → 2d78ded4，SFT-25 → 14e198c1，
#   GRPO 路线在训练导出 checkpoints/final、训练进程退出后用原训练卡（SFT-init → 9833282e，Direct → e2b6567f）。
# - 有卡空出（剩余 ≥ 40 GiB 连续 3 次、不是还没开评的 GRPO 路线的训练卡、我们没在用）时，把剩余题最多的评测
#   的剩余部分对半拆开，后一半在空卡上用 code-shard（--start-index）跑；原评测到新起点即 SIGTERM（已完成的题逐行写入）。
# - TEST 服务故障（日志含 endpoint unavailable 或服务不健康）时重启服务并 --resume，每段最多 MAX_RESUMES 次；其他失败不续跑。
# - 某个模型的各段都完成后，用 code-merge 的 merge_eval_shards.py 合并到 <主运行目录>-merged（只有一段也合并）。
# - 各段的起止与卡记在 fulltest_jobs.tsv，脚本可重复启动：已在跑的评测进程会被接管，不会重复启动。
# 不调用 nvidia-smi；按 UUID 绑卡；有 infomall 排队脚本或 GPU 容器时不占新卡。
# 2026-12-01 Phase I 收尾：Direct 训练已在其他设备完成 50/50，前 [0, DIRECT_START) 题已在 Ascend 评完（学生交接）。
#   Direct 不再等 sulab 训练目录，直接用交接的 final adapter（DIRECT_ADAPTER）从 DIRECT_START 起评，代码 code-direct
#   （ascend/direct-grpo-44@dd1d8f3 + 只记录 Observation 的日志提交，CUDA 路径与 code-sulab 相同）；
#   不自动合并（与 Ascend 前缀属跨后端，按 collab/phase1-closeout 写定的规则另行合并），各段完成后记为 segments_done。
# 用法：nohup setsid bash run_fulltest_queue.sh > run_fulltest_queue.log 2>&1 < /dev/null &
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date '+%F %T') $*"; }
MAX_RESUMES=${MAX_RESUMES:-6}
TOTAL=1343 MIN_SPLIT=200
DIRECT_START=${DIRECT_START:-506}
DIRECT_ADAPTER=${DIRECT_ADAPTER:-$EVAL/received/phase1-final-audit-handoff-v1/direct-grpo-final-adapter/training/final}
STATEF=~/yanhongfei/shop-rl/fulltest_jobs.tsv
C_2D=GPU-2d78ded4-4e50-31ff-231b-051a940b8f05 C_14=GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5
C_98=GPU-9833282e-b27a-4fec-7907-5ac6f2318c3f C_E2=GPU-e2b6567f-cc9e-b745-298e-56ed60a80e2b
CARDS=($C_2D $C_14 $C_98 $C_E2)
MODELS=(sft050 sft025 grpo-sft-init grpo-direct)
declare -A HOME=([sft050]=$C_2D [sft025]=$C_14 [grpo-sft-init]=$C_98 [grpo-direct]=$C_E2)
declare -A TRAIN=([sft050]=$RUNS/sulab-sft-single-persona-frac050-32k-4epochs-v1
                  [sft025]=$RUNS/sulab-sft-single-persona-frac025-32k-4epochs-v1
                  [grpo-sft-init]=$RUNS/project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1
                  [grpo-direct]=$RUNS/project-grpo-g8k8-u50-v1-direct-single_persona-seed1)
declare -A OUT=([sft050]=$RUNS/sulab-sft050-full-single_persona-seed1
                [sft025]=$RUNS/sulab-sft025-full-single_persona-seed1
                [grpo-sft-init]=$RUNS/sulab-grpo-sft-init-final-full-single_persona-seed1
                [grpo-direct]=$RUNS/sulab-grpo-direct-final-full-single_persona-seed1)
COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict --manifest $MANIFESTS/test_single_persona.json)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

rows() { [ -f $1/eval/episodes.jsonl ] && wc -l < $1/eval/episodes.jsonl || echo 0; }
complete() { python3 -c "import json,sys;sys.exit(0 if json.load(open('$1/eval/summary.json'))['complete'] else 1)" 2>/dev/null; }
healthy() { curl -s -m 5 127.0.0.1:5200/health | grep -q '"task_split":"test"'; }
free_gib() { CUDA_VISIBLE_DEVICES=$1 timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)" 2>/dev/null; }
card_ok() {
  local f n; f=$(free_gib $1)
  [ "${f:-0}" -ge 40 ] || return 1
  pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null && return 1
  n=$(gpu_containers) && [ "$n" = 0 ]
}
ready() {  # 模型的 adapter 已导出且训练进程已退出
  [ -f ${TRAIN[$1]}/checkpoints/final/adapter_config.json ] \
    && ! pgrep -f "train_(grpo|sft)\.py.*--output-dir ${TRAIN[$1]}( |\$)" >/dev/null
}
ensure_test() {
  healthy && return 0
  log "TEST 服务不健康，重启"
  (cd $CODE && $HELPER scripts/eval_env.py start) || return 1
  healthy
}

# 段：id = 模型@起点；起点 0 为主运行
declare -A J_MODEL=() J_START=() J_END=() J_CARD=() J_STATE=() J_PID=() J_TRIES=() MSTATE=() STREAK=() FREE=()  # STREAK：待启动段的卡连续空闲次数；FREE：空出可拆分的卡连续空闲次数
JOBS=()
jdir() { [ "${J_START[$1]}" = 0 ] && echo ${OUT[${J_MODEL[$1]}]} || echo ${OUT[${J_MODEL[$1]}]}-from${J_START[$1]}; }
jcode() { [ "${J_MODEL[$1]}" = grpo-direct ] && { echo $EVAL/code-direct; return; }
          [ "${J_START[$1]}" = 0 ] && echo $CODE || echo $EVAL/code-shard; }
adapter() { [ $1 = grpo-direct ] && echo $DIRECT_ADAPTER || echo ${TRAIN[$1]}/checkpoints/final; }
has_jobs() { local j; for j in "${JOBS[@]}"; do [ "${J_MODEL[$j]}" = $1 ] && return 0; done; return 1; }
jdone_rows() { [ "$(rows $(jdir $1))" -ge $(( J_END[$1] - J_START[$1] )) ] || complete $(jdir $1); }
add_job() {  # 模型 起点 终点 卡
  local id=$1@$2
  JOBS+=($id); J_MODEL[$id]=$1 J_START[$id]=$2 J_END[$id]=$3 J_CARD[$id]=$4 J_STATE[$id]=pending J_TRIES[$id]=0
}
save_state() { for j in "${JOBS[@]}"; do echo -e "${J_MODEL[$j]}\t${J_START[$j]}\t${J_END[$j]}\t${J_CARD[$j]}"; done > $STATEF; }
launch() {
  local j=$1 out; out=$(jdir $1)
  local old; old=$(pgrep -f "eval_policy.py.*--output-dir $out( |\$)" | head -1)
  if [ -n "$old" ]; then log "$j 已有评测进程 $old，接管"; J_PID[$j]=$old J_STATE[$j]=running; return 0; fi
  ensure_test || { log "TEST 服务启动失败，$j 下一分钟再试"; return 1; }
  local resume=(); [ -f $out/eval/episodes.jsonl ] && resume=(--resume)
  local extra=(); [ "${J_START[$j]}" != 0 ] && extra=(--start-index ${J_START[$j]})
  log "开始 $j → [${J_START[$j]}, ${J_END[$j]}) ${resume[*]}（${J_CARD[$j]}，$out）"
  ( cd $(jcode $j) && CUDA_VISIBLE_DEVICES=${J_CARD[$j]} exec $PY -u scripts/eval_policy.py "${resume[@]}" "${COMMON[@]}" \
      --adapter $(adapter ${J_MODEL[$j]}) --output-dir $out "${extra[@]}" \
      >> $EVAL/logs/$(basename $out).log 2>&1 < /dev/null ) &
  J_PID[$j]=$! J_STATE[$j]=running
}
stop_job() {
  local pid=${J_PID[$1]}
  kill -TERM $pid 2>/dev/null
  for _ in $(seq 60); do kill -0 $pid 2>/dev/null || return 0; sleep 5; done
  kill -KILL $pid 2>/dev/null
}
card_in_use() {  # 我们的某段在用这张卡，或它是还没开评的模型的主运行卡
  local c=$1 j m
  for j in "${JOBS[@]}"; do
    [ "${J_CARD[$j]}" = $c ] && { [ "${J_STATE[$j]}" = running ] || [ "${J_STATE[$j]}" = pending ]; } && return 0
  done
  for m in "${MODELS[@]}"; do
    [ "${HOME[$m]}" = $c ] && [ "${MSTATE[$m]}" = waiting ] && ! has_jobs $m && return 0
  done
  return 1
}

for m in "${MODELS[@]}"; do MSTATE[$m]=waiting; [ -d ${OUT[$m]}-merged ] && MSTATE[$m]=merged; done
[ -f $DIRECT_ADAPTER/adapter_model.safetensors ] || { log "缺少 Direct final adapter：$DIRECT_ADAPTER"; exit 1; }
if [ -f $STATEF ]; then
  while IFS=$'\t' read -r m s e c; do [ "${MSTATE[$m]}" = merged ] || add_job $m $s $e $c; done < $STATEF
fi
for m in sft050 sft025; do  # 消融两个模型立即排上；GRPO 等训练完成
  [ "${MSTATE[$m]}" = merged ] || [ -n "${J_MODEL[$m@0]:-}" ] || add_job $m 0 $TOTAL ${HOME[$m]}
done
has_jobs grpo-direct || add_job grpo-direct $DIRECT_START $TOTAL ${HOME[grpo-direct]}
save_state
log "开始（MAX_RESUMES=$MAX_RESUMES，已有段：${JOBS[*]:-无}）"

while true; do
  # 1. GRPO 训练完成后排上主运行
  for m in grpo-sft-init; do  # Direct 已在上面按交接排上
    [ "${MSTATE[$m]}" = waiting ] && [ -z "${J_MODEL[$m@0]:-}" ] && ready $m || continue
    log "$m 训练已完成，排上完整测试集"; add_job $m 0 $TOTAL ${HOME[$m]}; save_state
  done

  # 2. 待启动的段：已完成的标完成；在跑的接管；新的主运行要求卡空闲连续 3 次
  for j in "${JOBS[@]}"; do
    [ "${J_STATE[$j]}" = pending ] || continue
    if jdone_rows $j; then log "$j 已完成"; J_STATE[$j]=done; continue; fi
    if pgrep -f "eval_policy.py.*--output-dir $(jdir $j)( |\$)" >/dev/null; then launch $j; continue; fi
    c=${J_CARD[$j]}
    if card_ok $c; then STREAK[$c]=$(( ${STREAK[$c]:-0} + 1 )); else STREAK[$c]=0; fi
    [ "${STREAK[$c]}" -ge 3 ] && launch $j && STREAK[$c]=0
  done

  # 3. 运行中的段：到终点就停；退出后判断完成、续跑或放弃
  for j in "${JOBS[@]}"; do
    [ "${J_STATE[$j]}" = running ] || continue
    out=$(jdir $j)
    if kill -0 ${J_PID[$j]} 2>/dev/null; then
      if [ "${J_END[$j]}" -lt $TOTAL ] && [ "$(rows $out)" -ge $(( J_END[$j] - J_START[$j] )) ]; then
        log "$j 已到终点 ${J_END[$j]}（$(rows $out) 题），SIGTERM ${J_PID[$j]}"; stop_job $j; J_STATE[$j]=done
      fi
      continue
    fi
    wait ${J_PID[$j]} 2>/dev/null  # 接管的进程不是子进程，wait 立即返回
    if jdone_rows $j; then log "$j 完成（$(rows $out) 题）"; J_STATE[$j]=done
    elif [ "${J_TRIES[$j]}" -lt $MAX_RESUMES ] && { tail -c 20000 $EVAL/logs/$(basename $out).log | grep -q "endpoint unavailable" || ! healthy; }; then
      J_TRIES[$j]=$(( J_TRIES[$j] + 1 ))
      log "$j 因 TEST 服务故障中断（$(rows $out) 题），第 ${J_TRIES[$j]} 次续跑"
      launch $j || J_STATE[$j]=pending
    else
      log "$j 失败且不续跑（$(rows $out) 题，见 $EVAL/logs/$(basename $out).log 末尾）"; J_STATE[$j]=failed
    fi
  done

  # 4. 空出的卡：拆分剩余题最多的段（每轮最多拆一次）
  for c in "${CARDS[@]}"; do
    card_in_use $c && { FREE[$c]=0; continue; }
    if card_ok $c; then FREE[$c]=$(( ${FREE[$c]:-0} + 1 )); else FREE[$c]=0; fi
    [ "${FREE[$c]}" -ge 3 ] || continue
    best= left=0
    for j in "${JOBS[@]}"; do
      [ "${J_STATE[$j]}" = running ] || continue
      r=$(( J_END[$j] - J_START[$j] - $(rows $(jdir $j)) ))
      [ $r -gt $left ] && { best=$j left=$r; }
    done
    [ -n "$best" ] && [ $left -ge $MIN_SPLIT ] || continue
    s=$(( J_END[$best] - left / 2 ))
    log "卡 $c 空出：把 $best 剩余 $left 题的后一半 [$s, ${J_END[$best]}) 拆出"
    add_job ${J_MODEL[$best]} $s ${J_END[$best]} $c
    J_END[$best]=$s
    save_state
    launch ${J_MODEL[$best]}@$s || J_STATE[${J_MODEL[$best]}@$s]=pending
    FREE[$c]=0
    break
  done

  # 5. 合并
  for m in "${MODELS[@]}"; do
    [ "${MSTATE[$m]}" = waiting ] && has_jobs $m || continue
    parts=() all_done=1 any_failed=0
    for j in "${JOBS[@]}"; do
      [ "${J_MODEL[$j]}" = $m ] || continue
      case ${J_STATE[$j]} in done) ;; failed) any_failed=1 ;; *) all_done=0 ;; esac
    done
    if [ $any_failed = 1 ] && [ $all_done = 1 ]; then log "$m 有段失败，放弃合并"; MSTATE[$m]=failed; continue; fi
    [ $all_done = 1 ] || continue
    if [ $m = grpo-direct ]; then log "$m 各段完成，跨后端合并另行处理"; MSTATE[$m]=segments_done; continue; fi
    for j in $(for j in "${JOBS[@]}"; do [ "${J_MODEL[$j]}" = $m ] && echo "${J_START[$j]} $j"; done | sort -n | cut -d' ' -f2); do
      parts+=($(jdir $j))
    done
    log "$m 合并 ${parts[*]##*/}"
    if (cd $EVAL/code-merge && $PY scripts/merge_eval_shards.py --output-dir ${OUT[$m]}-merged "${parts[@]}"); then
      MSTATE[$m]=merged
      log "$m 完成: $(python3 -c "import json;s=json.load(open('${OUT[$m]}-merged/eval/summary.json'));print(s['complete'],s['episodes'],{k:round(v,3) for k,v in s['metrics'].items()})")"
    else log "$m 合并失败"; MSTATE[$m]=failed; fi
  done

  finished=1
  for m in "${MODELS[@]}"; do [ "${MSTATE[$m]}" = waiting ] && finished=0; done
  [ $finished = 1 ] && break
  sleep 60
done
log "全部结束：$(for m in "${MODELS[@]}"; do echo -n "$m=${MSTATE[$m]} "; done)"
