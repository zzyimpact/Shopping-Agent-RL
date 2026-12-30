# 用法: run_eval.sh <名称> <GPU_UUID> <输出目录名> [eval_policy 额外参数...]
. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
n=$1 u=$2 o=$3; shift 3
export CUDA_VISIBLE_DEVICES=$u PYTHONPATH=$CODE/src
cd $W
setsid nohup $PY $CODE/scripts/eval_policy.py --config $CFG --model-path $BASE --manifest $MANIFEST --endpoint $ENDPOINT \
  --output-dir $RUNS/$o "$@" >> $LOGDIR/eval_$n.log 2>&1 < /dev/null &
echo $! > $W/$n.pid; echo "$(date '+%F %T') $n pid=$! gpu=$u out=$o $*" | tee -a $LOGDIR/launch.log
