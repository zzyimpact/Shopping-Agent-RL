. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
p=$(cat $W/e0_shard0.pid); f=$RUNS/e0-v22-fulltest-seed1-shard0/eval/episodes.jsonl
while kill -0 $p 2>/dev/null; do
  n=$(cat $f 2>/dev/null | wc -l)
  if [ "$n" -ge 672 ]; then kill -INT $p; echo "$(date '+%F %T') shard0 rows=$n -> SIGINT $p"; break; fi
  sleep 30
done
