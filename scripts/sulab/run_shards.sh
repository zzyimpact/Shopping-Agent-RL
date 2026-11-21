#!/bin/bash
# T-004 分片提速：在两张空卡上从后段题号跑 SFT / 基础模型完整测试集（code-shard，--start-index），
# 主运行跑到分片起点后由 SIGINT 停下（已完成的题保留），之后用 merge_eval_shards.py 拼接。
# 不调用 nvidia-smi；按 UUID 绑卡；启动前确认卡空闲、无 infomall 脚本与 GPU 容器。
set -u
source ~/yanhongfei/shop-rl/shoprl_env.sh
log() { echo "== $(date "+%F %T") $*"; }
cd $EVAL/code-shard
pgrep -u "$(id -un)" -f "run_s[0-9]+\.sh" >/dev/null && { log "infomall 在运行，放弃"; exit 1; }
n=$(gpu_containers) || { log "docker 查询失败，无法确认 GPU 容器，放弃"; exit 1; }
[ "$n" != 0 ] && { log "有 GPU 容器，放弃"; exit 1; }
COMMON=(--config configs/training/eval_formal.yaml --scenario single_persona --model-path "$MODEL"
        --endpoint http://127.0.0.1:5200 --seed 1 --reward strict --manifest $MANIFESTS/test_single_persona.json)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
shard() {  # 名称 起点 UUID 额外参数...
  local n=$1 s=$2 gpu=$3; shift 3
  local main=$RUNS/sulab-$n-full-single_persona-seed1 out=$RUNS/sulab-$n-full-single_persona-seed1-from$s
  free=$(CUDA_VISIBLE_DEVICES=$gpu timeout 120 $PY -c "import torch;print(torch.cuda.mem_get_info(0)[0]//2**30)")
  [ "${free:-0}" -ge 40 ] || { log "$gpu 剩余 ${free:-?} GiB，不启动 $n 分片"; return 1; }
  local resume=(); [ -f "$out/eval/episodes.jsonl" ] && resume=(--resume)
  log "开始 $n 分片 [$s, 1343) ${resume[*]}（$gpu）"
  CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/eval_policy.py "${resume[@]}" "${COMMON[@]}" "$@" --start-index $s \
    --output-dir $out > $EVAL/logs/sulab-$n-full-from$s.log 2>&1 &
  (  # 主运行到达分片起点就停
    while [ "$(wc -l < $main/eval/episodes.jsonl)" -lt "$s" ]; do sleep 30; done
    pid=$(pgrep -f "eval_policy.py.*--output-dir $main\$")
    log "$n 主运行已到 $s 题，SIGINT $pid"; [ -n "$pid" ] || exit 0
    kill -INT $pid
    for _ in $(seq 60); do kill -0 $pid 2>/dev/null || { log "$n 主运行已退出"; exit 0; }; sleep 10; done
    log "$n 主运行 10 分钟未响应 SIGINT，改发 SIGTERM（已完成的题已逐行写入）"; kill -TERM $pid
  ) &
}
shard sft 860 GPU-2d78ded4-4e50-31ff-231b-051a940b8f05 --adapter "$ADAPTER"
shard base 823 GPU-14e198c1-8b10-57cc-af5c-81246f88a3e5
wait
log "分片与监视全部结束"
