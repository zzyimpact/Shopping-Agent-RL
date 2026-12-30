W=$HOME/yanhongfei/shop-rl/phase2-v22-fulltest
CODE=$W/code-v22-fulltest RECV=$W/inputs RUNS=$W/runs LOGDIR=$W/logs META=$W/env_meta
PY=$HOME/.conda/envs/yanhongfei_shoprl_train/bin/python
ENV_PY=$HOME/.conda/envs/yanhongfei_shoprl_env/bin/python
ROOT=$HOME/yanhongfei/shop-rl/autodl-root/root; ENV_ROOT=$ROOT/data/shopsim
BASE=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
MANIFEST=$RECV/test_single_persona.json CFG=$CODE/configs/experiments/phase2_test_cuda_v2_2.yaml ENDPOINT=http://127.0.0.1:5202
export NO_PROXY=127.0.0.1,localhost HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
