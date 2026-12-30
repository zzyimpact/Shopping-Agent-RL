. $HOME/yanhongfei/shop-rl/phase2-v22-fulltest/env.sh
export UPSTREAM_ROOT=$ROOT/ShopSimulator SHOPSIM_SEARCH_ROOT=$ENV_ROOT/search_engine
export PYTHONPATH=$CODE/src:$UPSTREAM_ROOT/shop_env:$UPSTREAM_ROOT/shop_env/shop_env
cd $LOGDIR
setsid nohup $ENV_PY $CODE/scripts/remote_teacher_env_service.py --host 127.0.0.1 --port 5202 \
 --catalog $ENV_ROOT/catalog-fine-runtime.json --search-root $ENV_ROOT/search_engine --manifests $ENV_ROOT/manifests \
 --task-split test --eval-seed 1 --protocol-version v2 --single-threaded \
 --source-fingerprint 2c8373d721766f0c1c5c98292bc59bbea2f6bbaef139eb20ac00fb09fd5ef67b \
 >> $LOGDIR/shopsim_v22_test_5202.log 2>&1 < /dev/null &
echo $! > $W/env.pid
