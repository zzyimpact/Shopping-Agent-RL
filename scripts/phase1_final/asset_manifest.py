"""生成 master_artifact_manifest.csv（WP05 §4 草稿）。"""
# 注：本脚本保存于 Phase I 收尾资产盘点（2026-12-01），输入依赖当次采集的中间文件，作为生成过程记录归档；补评结束后需重新采集再运行。
import csv, json, sys

REPO = '/data/ubuntu/hongfei_1/Shopping-Agent-RL'
OUT = sys.argv[1]
URL = 'https://github.com/zzyimpact/Shopping-Agent-RL/releases/download/{tag}/{name}'
idx = {d['release_asset']: d for d in json.load(open(REPO + '/experiments/archive/index.json'))}

cols = ['asset_id', 'logical_run_id', 'category', 'variant', 'coverage', 'completeness', 'source_provenance',
        'files', 'bytes', 'sha256', 'release_tag', 'asset_name', 'storage_ref', 'extract_root', 'dependencies',
        'local_destination_hint', 'delivery_status', 'receipt_status', 'limitations_missing_reason']
rows = []

def cat_of(name, content):
    n = name.lower()
    if n in ('sha256sums', 'files.tsv.gz'): return 'checksum-index'
    if 'adapter' in n: return 'adapter'
    if 'checkpoint' in n: return 'checkpoint'
    if n.endswith('-ops.tar.gz') or 'services' in n or 'test-service' in n: return 'ops-service-log'
    if 'teacher' in n: return 'teacher-data'
    if 'inputs' in n or n.endswith('.json') or 'replay-inputs' in n: return 'inputs-manifest'
    if 'admission' in n or 'memory-diagnostic' in n: return 'train-admission'
    if n.startswith('project-grpo-g8k8') or ('sft-single-persona' in n and '32k' in n) or 'frac0' in n: return 'train-run'
    if 'mac-mps' in n or 'preflight' in n or 'migration' in n: return 'diagnostic'
    return 'eval-run'

SUPERSEDED = {'sulab-sft025-full-single_persona-seed1.tar.gz', 'sulab-sft025-full-single_persona-seed1-from1090.tar.gz',
              'sulab-sft050-full-single_persona-seed1.tar.gz'}
STUDENT_TAG = 'phase1-final-audit-handoff-v1'

for i, r in enumerate(csv.DictReader(open(REPO + '/collab/PHASE1_RELEASE_ASSETS.tsv'), delimiter='\t'), 1):
    tag, name = r['release_tag'], r['attachment']
    meta = idx.get(name, {})
    unit = meta.get('name') or name.replace('.tar.gz', '')
    variant = 'merged' if unit.endswith('-merged') else ('checksum' if name in ('SHA256SUMS', 'files.tsv.gz') else 'raw')
    if '-from' in unit: variant = 'raw-shard'
    cov = r['范围或实验状态']
    complete = ''
    if meta.get('episodes') is not None:
        complete = 'complete' if meta.get('complete') else 'partial'
        cov = f"{meta['episodes']} 题；" + cov
    if name in SUPERSEDED: complete = 'partial（已被 12-01 续评取代）'
    if tag == STUDENT_TAG:
        receipt = 'RECEIVED_VERIFIED'
        lim = '学生本人上传的原件，视为学生持有；老师侧已下载并 sha256sum -c 12/12 OK'
    else:
        receipt = 'RECEIPT_PENDING'
        lim = '老师侧上传；无学生本地下载/校验回执'
    if name in SUPERSEDED:
        lim += '；sulab 原目录 12-01 已 --resume 追加，最终以新 Release 完整 1343 题版本为准'
    if name == 'direct-grpo-fulltest-partial-and-ascend-logs.tar.gz':
        lim += '；Direct Ascend 分片 [0,506)，最终 Direct 合并资产的输入之一'
    dep = 'Qwen/Qwen3-8B@b968826d' if cat_of(name, '') in ('adapter', 'checkpoint', 'train-run') else ''
    rows.append(dict(asset_id=f'R{i:03d}', logical_run_id=unit, category=cat_of(name, r['内容或运行']), variant=variant,
                     coverage=cov, completeness=complete or r['范围或实验状态'][:40], source_provenance=r['原始来源'],
                     files=name, bytes=r['bytes'], sha256=r['sha256'], release_tag=tag, asset_name=name,
                     storage_ref=URL.format(tag=tag, name=name), extract_root=r['解包入口'], dependencies=dep,
                     local_destination_hint=f'~/shop-rl-assets/releases/{tag}/（下载）→ ~/shop-rl-assets/extracted/{tag}/（解包，只读）',
                     delivery_status='PUBLISHED', receipt_status=receipt, limitations_missing_reason=lim))

# ---------- 待交付 / 新资产 ----------
E = 'sulab:~/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval'
NEW = [
 # Direct
 dict(logical_run_id='e2-direct-grpo-final-fulltest-single_persona-seed1', category='eval-run', variant='merged（mixed-backend）',
      coverage='目标 1343 题 = Ascend [0,506) + NVIDIA [506,1343)', completeness='NOT_YET_CREATED（NVIDIA 段 36/837）',
      source_provenance='按 STATUS 4 节 19:30 预先写定的合并规则，scripts/merge_cross_backend_eval.py；Ascend dd1d8f3 / NVIDIA 624c921',
      files='（待生成）merged run 目录 + 合并校验报告', bytes='估计 tar.gz 约 5–8 MB', release_tag='（新）见 README 拆包方案 P1',
      dependencies='R001（Ascend 分片）、N002（NVIDIA 分片）、Direct final adapter R005', delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='等待 GPU 再授权续评 801 题；跨后端合并，条件不满足时只交付分段'),
 dict(logical_run_id='sulab-grpo-direct-final-full-single_persona-seed1-from506', category='eval-run', variant='raw-shard',
      coverage='[506,542) 36/837 题；每轮含 policy_observation', completeness='IN_PROGRESS',
      source_provenance=E + '/runs/<id>；code-direct 624c921；adapter sha 52027b0d…；GPU e2b6567f', files='6 文件',
      bytes='1623723', sha256='见 sulab_inventory.csv S036 与 yb sulab-partial-20261201/remote.sha',
      storage_ref=E + '/runs/sulab-grpo-direct-final-full-single_persona-seed1-from506', release_tag='（新）P1',
      delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING', limitations_missing_reason='评测暂停（21:38 交还 GPU）；本机有 12-01 21:55 备份'),
 dict(logical_run_id='sulab-grpo-direct-final-full-single_persona-seed1-from506', category='eval-log', variant='raw',
      coverage='evaluator 控制台', completeness='IN_PROGRESS', source_provenance=E + '/logs/', files='sulab-grpo-direct-final-full-single_persona-seed1-from506.log',
      bytes='220322', sha256='ff1bdc14da3f5deb52f154efd76dc052f95eddda07dda2203e4f86f36b75d51a', release_tag='（新）P1',
      delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING', limitations_missing_reason='续跑后继续追加'),
 # SFT
 dict(logical_run_id='e1-sft025-fulltest-single_persona-seed1', category='eval-run', variant='merged',
      coverage='目标 1343 = [0,1090) + [1090,1343)', completeness='NOT_YET_CREATED', source_provenance='scripts/merge_eval_shards.py（同后端，现有合同）',
      files='（待生成）', bytes='估计 tar.gz 约 3 MB', release_tag='（新）P2', dependencies='N005、N006',
      delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING', limitations_missing_reason='剩余 187 + 177 题'),
 dict(logical_run_id='sulab-sft025-full-single_persona-seed1', category='eval-run', variant='raw-shard',
      coverage='[0,1090) 已完成 903', completeness='IN_PROGRESS', source_provenance=E + '/runs/<id>；code-sulab 0377805；原位 --resume',
      files='7 文件', bytes='26126633', sha256='episodes c67cacd6…；responses 7e27d7fa…（12-01 21:38 快照）', release_tag='（新）P2',
      dependencies='SFT-25 adapter（R：sulab-sft-single-persona-frac025-32k-4epochs-v1）', delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='旧版（863 题）在 t014 Release，已被取代'),
 dict(logical_run_id='sulab-sft025-full-single_persona-seed1-from1090', category='eval-run', variant='raw-shard',
      coverage='[1090,1343) 已完成 76', completeness='IN_PROGRESS', source_provenance=E + '/runs/<id>；code-shard 9de457c',
      files='6 文件', bytes='1814645', sha256='episodes 3acee8b5…；responses ab757dac…', release_tag='（新）P2',
      delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING', limitations_missing_reason='旧版（30 题）在 t014 Release，已被取代'),
 dict(logical_run_id='sulab-sft050-full-single_persona-seed1', category='eval-run', variant='raw（单目录覆盖全集）',
      coverage='[0,1343) 已完成 1206', completeness='IN_PROGRESS', source_provenance=E + '/runs/<id>；code-sulab 0377805',
      files='7 文件', bytes='28044877', sha256='episodes 9b09a9f7…；responses c79d30f2…', release_tag='（新）P2',
      dependencies='SFT-50 adapter（R：sulab-sft-single-persona-frac050-32k-4epochs-v1）', delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='剩余 137 题；旧版（1164 题）在 t014 Release，已被取代'),
 dict(logical_run_id='sft025/sft050 evaluator logs', category='eval-log', variant='raw', coverage='三段控制台（含 12-01 追加）',
      completeness='IN_PROGRESS', source_provenance=E + '/logs/', files='sulab-sft025-full-single_persona-seed1.log; -from1090.log; sulab-sft050-full-single_persona-seed1.log',
      bytes='12702483', sha256='c20f2714… / 94258b14… / b8fe5e77…', release_tag='（新）P2', delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING'),
 # 12-01 运维
 dict(logical_run_id='closeout-fulltest-ops-20261201', category='ops-service-log', variant='raw',
      coverage='队列脚本/日志/段表/备份、外置资源哈希、部署 bundle、TEST 服务日志', completeness='IN_PROGRESS',
      source_provenance='sulab ~/yanhongfei/shop-rl/ 根目录 + logs/shop_env_test_5200.log',
      files='run_fulltest_queue.sh; run_fulltest_queue.log; fulltest_jobs.tsv; fulltest_jobs.tsv.bak-20261201; external-files.sha256; shop_env_test_5200.log',
      bytes='约 16.1 MB（服务日志 16064036 为主）', sha256='见 sulab_inventory.csv', release_tag='（新）P1/P2 各带一份或单独 ops 附件',
      delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='服务日志本机尚无副本；sulab-services-20261125 中 15690331 B 旧版已核为字节前缀；日志仍在增长（重放试点使用中），交付时取最终快照'),
 # 老师侧独有历史
 dict(logical_run_id='p0-grpo-persona-20261004-161129', category='perf-probe', variant='raw',
      coverage='T-008 P0：off / wall / cuda 三种模式各 1–4 步 GRPO + performance-summary.json', completeness='complete（按原运行）',
      source_provenance='AutoDL /root/autodl-tmp/shop-rl-eval/runs/（2026-10-04），2026-11-18 sync_autodl.sh 镜像到 sulab；代码 3cde585 + 2b50338 改动（已核对一致）',
      files='117 文件（7 个 checkpoint 目录含 6 份 optimizer.pt）', bytes='696085423', sha256='逐文件 sha256 已现算（scratchpad，可在打包时生成 files.tsv）',
      storage_ref=E + '/runs/p0-grpo-persona-20261004-161129', release_tag='（新）P3', dependencies='Qwen/Qwen3-8B@b968826d',
      delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='学生补取清单中“AutoDL P0 原始运行未定位”——实际在 sulab 镜像中找到；未见 OOM 记录（OOM 可能在 AutoDL 其他目录，未访问）'),
 dict(logical_run_id='p0-grpo-persona-启动尝试（6 个目录）', category='perf-probe', variant='raw',
      coverage='155242/155320/155400/155540/155752 只有代码指纹；2b50338 启动失败 console', completeness='失败/中止', source_provenance='同上',
      files='20 文件', bytes='10494', storage_ref=E + '/runs/p0-grpo-persona-*', release_tag='（新）P3', delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING'),
 dict(logical_run_id='p0-code-worktree-dirty-diff', category='code', variant='raw', coverage='code/ 相对 3cde585 的 11 个改动文件',
      completeness='complete', source_provenance=E + '/code', files='11 文件', bytes='', storage_ref='git: origin/p0/grpo-throughput-instrumentation@2b50338（基于 3cde585）',
      delivery_status='IN_GIT（不需上传）', receipt_status='N/A', limitations_missing_reason='11/11 文件 sha256 与 git show 2b50338 逐字节一致'),
 dict(logical_run_id='sulab-misc-logs', category='ops-service-log', variant='raw',
      coverage='mac-benchmark-test-5201.log（T-011 Mac 测速期间 sulab TEST 服务）、shop_env_train_5100_sulab.log（Liger B TRAIN 服务）、base-single-persona-fixed128-sanitized-v1.log、command-paste-error-20260929.txt、shop_agent.log×2',
      completeness='complete', source_provenance=E + '/logs/ 与 sulab 根目录、code/', files='6 文件', bytes='约 5.3 MB（shop_agent.log 4217849 + code/shop_agent.log 约 0.95 MB + 其余 0.1 MB）',
      release_tag='（新）P3', delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING'),
 dict(logical_run_id='sulab-misc-ops', category='ops-service-log', variant='raw',
      coverage='未进归档的根目录脚本/日志：archive_t005_t014.*、archive_t010_records.*、archive_t014_handoff.log、run_grpo_fulltest.*、run_queue.log.20261120、run_queue.sh.bak-20261121、run_grpo_direct.log.superseded、t010_cleanup.log、sync_autodl.*、install_envs.*、teacher-req.txt、train-req.txt、full_test_report.py、grpo_liger_admission.yaml、environment-20261120.json、index-before-t014.json',
      completeness='complete', source_provenance='sulab ~/yanhongfei/shop-rl/', files='约 24 文件', bytes='约 0.1 MB', release_tag='（新）P3',
      delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING'),
 dict(logical_run_id='liger-a-32500-probe-console', category='console', variant='摘录',
      coverage='Liger A 真实 8B 32500-token 探针命令与 JSON 输出', completeness='仅终端输出（grep|tail 后）',
      source_provenance='yb Claude Code 会话 fcc649ca…jsonl 第 1809–1810 行，2026-11-20T03:04:51Z；sulab 无文件',
      files='（待摘录）liger-a-probe-console.txt', bytes='<5 KB', release_tag='（新）P3', delivery_status='NOT_STARTED', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='脚本未落盘；完整 stderr 已被过滤，无法复原'),
 dict(logical_run_id='t011-mac-benchmark-raw', category='perf-probe', variant='raw',
      coverage='runs/mac-mps-benchmark-v{1,2}/、mac-mps-sft-length-benchmark-v1/、mac-mps-combined-estimate.json、data/mac-benchmark/probe-torch214.log',
      completeness='MISSING', source_provenance='老师 Mac 本地项目目录', files='', bytes='', release_tag='',
      delivery_status='NOT_LOCATED', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='位置在老师 Mac，未访问；sulab 上只找到对应 TEST 服务日志 mac-benchmark-test-5201.log'),
 # 分析
 dict(logical_run_id='phase1-final-analysis', category='analysis', variant='derived',
      coverage='experiments/results/phase1_final/（teacher/training/eval/engineering audit、analysis、diagnosis、assets）', completeness='IN_PROGRESS',
      source_provenance='本仓库 main；脚本 regenerate.sh 等', files='97+ 文件', bytes='21247726（tar.gz 约 6.6 MB）',
      release_tag='Git（小文件）+（新）P4（diagnosis 大表等）', delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING',
      limitations_missing_reason='待 E2/SFT-25/50 完整后重跑；badcase_bank.jsonl 9.5 MB 等 3 个大表未入 Git'),
 dict(logical_run_id='replay-pilot-20261201', category='analysis', variant='raw', coverage='环境重放试点', completeness='IN_PROGRESS',
      source_provenance='sulab ~/yanhongfei/shop-rl/replay-pilot-20261201/（另一子 Agent）', release_tag='（新）P4',
      delivery_status='IN_PROGRESS', receipt_status='RECEIPT_PENDING', limitations_missing_reason='非本盘点范围，交回后登记'),
 # 不回传 / 可重建
 dict(logical_run_id='qwen3-8b-base', category='public-model', variant='external', coverage='Qwen/Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218',
      completeness='complete', source_provenance='Hugging Face；sulab 共享缓存', bytes='约 16 GB', storage_ref='https://huggingface.co/Qwen/Qwen3-8B',
      delivery_status='NOT_TRANSFERRED（可重建）', receipt_status='N/A', limitations_missing_reason='分片哈希见学生迁移包 ascend-migration/model-assets/weights.sha256'),
 dict(logical_run_id='qwen3.8-27b-fp8', category='public-model', variant='external', coverage='Qwen/Qwen3.8-27B-FP8 revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a',
      completeness='complete', source_provenance='sulab 共享缓存', bytes='约 29 GB', delivery_status='NOT_TRANSFERRED（可重建）', receipt_status='N/A'),
 dict(logical_run_id='shopsim-runtime-catalog-index', category='environment', variant='rebuildable', coverage='catalog-fine-runtime.json + Lucene 索引',
      completeness='complete', source_provenance='sulab autodl-root/root/data/shopsim', bytes='约 245 MB', delivery_status='NOT_TRANSFERRED（可重建）', receipt_status='N/A',
      limitations_missing_reason='哈希在学生 external-files.sha256（12-01 核对 20/20）；重建 scripts/build_catalog_fine_index.py'),
 dict(logical_run_id='python-envs', category='environment', variant='rebuildable', coverage='conda yanhongfei_shoprl_train / _env',
      source_provenance='sulab ~/.conda/envs', delivery_status='NOT_TRANSFERRED（可重建）', receipt_status='N/A',
      limitations_missing_reason='版本见 experiments/archive/environment*.json 与 requirements-*.txt'),
 dict(logical_run_id='release-staging-copies', category='staging', variant='duplicate', coverage='sulab handoff-*/release*/ 与 yb recv/<tag>/',
      source_provenance='旧 Release 打包暂存与下载副本', bytes='约 4.6 GB（sulab）+ 12.5 GB（yb recv 含解包）', delivery_status='NOT_TRANSFERRED（重复）', receipt_status='N/A',
      limitations_missing_reason='学生接收确认前不删除'),
]
for j, r in enumerate(NEW, 1):
    r.setdefault('local_destination_hint', '~/shop-rl-assets/releases/<新 tag>/ → ~/shop-rl-assets/extracted/<新 tag>/')
    rows.append({c: r.get(c, '') for c in cols} | {'asset_id': f'N{j:03d}'})

with open(OUT + '/master_artifact_manifest.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(len(rows))
