# sulab 上运行 Shopping-Agent-RL 评测的公共环境变量（source 使用）。
export SHOPRL_REMOTE_ROOT=$HOME/yanhongfei/shop-rl/autodl-root/root
export SHOPRL_ENV_PYTHON=$HOME/.conda/envs/yanhongfei_shoprl_env/bin/python
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
EVAL=$SHOPRL_REMOTE_ROOT/autodl-tmp/shop-rl-eval
CODE=$EVAL/code-sulab
RUNS=$EVAL/runs
PY=$HOME/.conda/envs/yanhongfei_shoprl_train/bin/python
HELPER=/usr/bin/python3   # eval_env.py 需要 os.pidfd_open，conda 的 Python 没有
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
MANIFESTS=$SHOPRL_REMOTE_ROOT/data/shopsim/manifests
ADAPTER=$RUNS/sft-single-persona-full32k-4epochs-v1/checkpoints/final
FEWSHOT_DATA=$CODE/data/sft_frozen/single_persona_budgeted_v1/train.jsonl
export PYTHONPATH=$CODE/src
