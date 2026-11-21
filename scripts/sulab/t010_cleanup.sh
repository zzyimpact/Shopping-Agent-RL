#!/bin/bash
# T-010 评测进程结束后删除 vLLM 容器，释放 GPU-2d78ded4。
while pgrep -f "[e]val_policy.py.*qwen38-27b" >/dev/null; do sleep 60; done
echo "$(date "+%F %T") eval 结束，删除容器" >> ~/yanhongfei/shop-rl/t010_cleanup.log
docker rm -f yanhongfei-shoprl-t010 >> ~/yanhongfei/shop-rl/t010_cleanup.log 2>&1
