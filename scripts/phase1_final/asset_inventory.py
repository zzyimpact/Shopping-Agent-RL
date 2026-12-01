"""生成 sulab_inventory.csv 与 master_artifact_manifest.csv（WP05 §3–4 盘点草稿）。
# 注：本脚本保存于 Phase I 收尾资产盘点（2026-12-01），输入依赖当次采集的中间文件，作为生成过程记录归档；补评结束后需重新采集再运行。

输入均为本次只读采集的中间文件（scratchpad）与仓库内归档记录；不访问网络。
"""
import csv, os, sys, collections, json

S = sys.argv[1]
OUT = sys.argv[2]
REPO = '/data/ubuntu/hongfei_1/Shopping-Agent-RL'
A = REPO + '/experiments/archive'
REPO_URL = 'https://github.com/zzyimpact/Shopping-Agent-RL/releases/tag/'
EVAL = '~/yanhongfei/shop-rl/autodl-root/root/autodl-tmp/shop-rl-eval'
ROOT = '~/yanhongfei/shop-rl'

# ---------- 读入采集结果 ----------
files = {}
for l in open(S + '/sulab_runs_files.tsv'):
    p, b, m = l.rstrip('\n').split('\t')
    files[p] = (int(b), m)
sha = {}
for l in open(S + '/sulab_runs_sha.txt'):
    h, p = l.rstrip('\n').split('  ', 1)
    sha[p] = h
runs = sorted({p.split('/')[0] for p in files})

idx = {d['name']: d for d in json.load(open(A + '/index.json'))}

def arch_rows(unit):
    fp = os.path.join(A, unit, 'files.tsv')
    if not os.path.exists(fp):
        return None
    return list(csv.DictReader(open(fp), delimiter='\t'))

# 运行目录用途/身份（人工核对 config/run_manifest/HANDOFF 后填写）
PURPOSE = {
    'admission-direct-grpo-single-seed1': ('GRPO admission（Direct，single，AutoDL 早期）', 'train-admission'),
    'admission-direct-grpo-single-seed1-v2': ('GRPO admission v2（Direct，single，AutoDL）', 'train-admission'),
    'base-single-persona-fixed128-sanitized-post32k-v1': ('E0 Base fixed-128（AutoDL）', 'eval'),
    'e1-sft025-128-single_persona-seed1': ('SFT-25% fixed-128', 'eval'),
    'e1-sft050-128-single_persona-seed1': ('SFT-50% fixed-128', 'eval'),
    'p0-grpo-persona-20261004-155242': ('T-008 P0 吞吐探针：中止的启动（只有代码指纹）', 'perf-probe'),
    'p0-grpo-persona-20261004-155320': ('T-008 P0 吞吐探针：中止的启动（只有代码指纹）', 'perf-probe'),
    'p0-grpo-persona-20261004-155400': ('T-008 P0 吞吐探针：中止的启动（只有代码指纹）', 'perf-probe'),
    'p0-grpo-persona-20261004-155540': ('T-008 P0 吞吐探针：中止的启动（只有代码指纹）', 'perf-probe'),
    'p0-grpo-persona-20261004-155752': ('T-008 P0 吞吐探针：中止的启动（只有代码指纹）', 'perf-probe'),
    'p0-grpo-persona-20261004-161129': ('T-008 P0 GRPO 吞吐实测正式运行（off/wall/cuda 三模式，含 metrics、console、checkpoint、performance-summary）', 'perf-probe'),
    'p0-grpo-persona-2b50338': ('T-008 P0 首次启动失败（未指定单卡 CUDA_VISIBLE_DEVICES，ValueError）', 'perf-probe'),
    'p6a-base-128-single-persona-seed1-v4': ('早期 Base fixed-128（single_persona）', 'eval'),
    'p6a-base-128-single-seed1': ('早期 Base fixed-128（single）作废/中断', 'eval'),
    'p6a-base-128-single-seed1-v2': ('早期 Base fixed-128（single）中断', 'eval'),
    'p6a-base-128-single-seed1-v3': ('早期 Base fixed-128（single）中断', 'eval'),
    'p6a-base-128-single-seed1-v4': ('早期 Base fixed-128（single）', 'eval'),
    'p6a-decoding-diagnostic-nonthinking-sampling-seed1': ('解码诊断 6 题', 'eval'),
    'project-grpo-g8k8-u50-v1-direct-single_persona-seed1': ('正式 Direct GRPO 训练（sulab 1–42 步段）', 'train'),
    'project-grpo-g8k8-u50-v1-sft-init-single_persona-seed1': ('正式 SFT-init GRPO 训练 1–50', 'train'),
    'sft-single-persona-full32k-4epochs-v1': ('正式 SFT 训练（E1）', 'train'),
    'sft-single-persona-fixed128-sanitized-v1': ('E1 SFT fixed-128', 'eval'),
    'sulab-base-full-single_persona-seed1': ('E0 Base full-test 分片 [0,899)', 'eval'),
    'sulab-base-full-single_persona-seed1-from823': ('E0 Base full-test 分片 [823,1343)', 'eval'),
    'sulab-base-full-single_persona-seed1-merged': ('E0 Base full-test 合并 1343', 'eval'),
    'sulab-fewshot2-128-single_persona-seed1': ('Few-shot-2 fixed-128', 'eval'),
    'sulab-grpo-direct-ckpt14-128-single_persona-seed1': ('Direct ckpt14 fixed-128', 'eval'),
    'sulab-grpo-direct-final-full-single_persona-seed1-from506': ('Direct final full-test NVIDIA 分片 [506,1343)（本轮 12-01，进行中）', 'eval'),
    'sulab-grpo-liger-admission-single_persona-seed1': ('Liger B 在线 admission（T-011）', 'train-admission'),
    'sulab-grpo-sft-init-ckpt26-128-single_persona-seed1': ('SFT-init ckpt26 fixed-128', 'eval'),
    'sulab-grpo-sft-init-final-full-single_persona-seed1': ('E3 SFT-init GRPO final full-test', 'eval'),
    'sulab-grpo-sft-init-final-full-single_persona-seed1-merged': ('E3 full-test 合并视图', 'eval'),
    'sulab-qwen38-27b-fp8-128-single_persona-seed1': ('27B FP8 参考 fixed-128', 'eval'),
    'sulab-qwen38-27b-fp8-128-tokens1024-diagnostic': ('27B 1024-token 诊断 fixed-128', 'eval'),
    'sulab-sft-full-single_persona-seed1': ('E1 SFT full-test 分片 [0,1029)', 'eval'),
    'sulab-sft-full-single_persona-seed1-from860': ('E1 SFT full-test 分片 [860,1343)', 'eval'),
    'sulab-sft-full-single_persona-seed1-merged': ('E1 SFT full-test 合并 1343', 'eval'),
    'sulab-sft-single-persona-frac025-32k-4epochs-v1': ('SFT-25% 训练', 'train'),
    'sulab-sft-single-persona-frac050-32k-4epochs-v1': ('SFT-50% 训练', 'train'),
    'sulab-sft025-full-single_persona-seed1': ('SFT-25% full-test 主段 [0,1090)（本轮继续追加）', 'eval'),
    'sulab-sft025-full-single_persona-seed1-from1090': ('SFT-25% full-test 分段 [1090,1343)（本轮继续追加）', 'eval'),
    'sulab-sft050-full-single_persona-seed1': ('SFT-50% full-test [0,1343)（本轮继续追加）', 'eval'),
}
for r in runs:
    if r not in PURPOSE and r.startswith('sft-'):
        PURPOSE[r] = ('SFT 显存准入/诊断（早期）', 'train-admission')

def contents(r):
    ps = [p for p in files if p.startswith(r + '/')]
    tags = []
    if any('/checkpoints/checkpoint-' in p for p in ps): tags.append('checkpoint(含 optimizer)' if any(p.endswith('optimizer.pt') for p in ps) else 'checkpoint')
    if any(p.endswith('adapter_model.safetensors') for p in ps): tags.append('adapter')
    if any(p.endswith('eval/episodes.jsonl') for p in ps): tags.append('逐题 episodes')
    if any(p.endswith('eval/responses.jsonl') for p in ps): tags.append('逐轮 responses')
    if any(p.endswith('metrics.jsonl') for p in ps): tags.append('metrics')
    if any(p.endswith('.console.log') for p in ps): tags.append('console')
    return '; '.join(tags)

IN_PROGRESS = {'sulab-sft025-full-single_persona-seed1', 'sulab-sft025-full-single_persona-seed1-from1090',
               'sulab-sft050-full-single_persona-seed1', 'sulab-grpo-direct-final-full-single_persona-seed1-from506'}

inv = []
cols = ['row_id', 'location', 'path', 'kind', 'files', 'bytes', 'mtime_latest', 'identity_purpose', 'contents',
        'archive_unit', 'release_tag', 'release_asset', 'compare_method', 'compare_result', 'classification', 'note']

def add(**k):
    k.setdefault('row_id', f'S{len(inv)+1:03d}')
    inv.append({c: k.get(c, '') for c in cols})

for r in runs:
    ps = [p for p in files if p.startswith(r + '/')]
    nbytes = sum(files[p][0] for p in ps)
    mt = max(files[p][1] for p in ps)
    purpose, kind = PURPOSE.get(r, ('', ''))
    ar = arch_rows(r)
    rt = idx.get(r, {})
    if ar is None:
        if r in IN_PROGRESS:
            cls, res, method, note = 'NEW_IN_PROGRESS', '未归档（本轮新增）', 'sha256（sulab 现算）', '已备份到 yb sulab-partial-20261201（14 个 eval 文件哈希一致）；评测暂停，完成后合并归档'
        else:
            cls, res, method, note = 'SULAB_ONLY', '未归档；不在任何 Release', 'sha256（sulab 现算，全部文件）', '来源 AutoDL /root/autodl-tmp/shop-rl-eval/runs，2026-11-18 由 sync_autodl.sh 镜像到 sulab'
        add(location='sulab:' + EVAL + '/runs', path=r, kind=kind, files=len(ps), bytes=nbytes, mtime_latest=mt,
            identity_purpose=purpose, contents=contents(r), compare_method=method, compare_result=res, classification=cls, note=note)
        continue
    arch = {r + '/' + x['path'][4:]: (int(x['bytes']), x['sha256']) for x in ar if x['path'].startswith('run/')}
    same_sha = diff_sha = same_size = diff_size = nohash = 0
    for p in ps:
        if p not in arch: diff_size += 1; continue
        if p in sha:
            if sha[p] == arch[p][1]: same_sha += 1
            else: diff_sha += 1
        else:
            nohash += 1
            if files[p][0] == arch[p][0]: same_size += 1
            else: diff_size += 1
    missing = len([p for p in arch if p not in files])
    if diff_sha == 0 and diff_size == 0 and missing == 0:
        if nohash:
            method, res = 'size_vs_files.tsv（未现算哈希：目录 >1 GB 或 SSH 超时）', f'{same_size}/{len(ps)} 文件大小一致'
        else:
            method, res = 'sha256_vs_files.tsv', f'{same_sha}/{len(ps)} 文件 sha256 一致'
        cls = 'IN_RELEASE_VERIFIED'
        note = ''
    else:
        method = 'sha256_vs_files.tsv'
        res = f'一致 {same_sha}，不同 {diff_sha + diff_size}，归档有而 sulab 无 {missing}'
        cls = 'IN_RELEASE_SUPERSEDED' if r in IN_PROGRESS else 'MISMATCH'
        note = '旧 Release 为 11-25 停机时的部分结果；12-01 补评在原目录 --resume 追加（config/run_manifest/errors 不变，episodes/responses/summary/metrics 增长）' if r in IN_PROGRESS else '需复核'
    add(location='sulab:' + EVAL + '/runs', path=r, kind=kind, files=len(ps), bytes=nbytes, mtime_latest=mt,
        identity_purpose=purpose, contents=contents(r), archive_unit=r, release_tag=rt.get('release_tag', ''),
        release_asset=rt.get('release_asset', ''), compare_method=method, compare_result=res, classification=cls, note=note)

# ---------- logs/ ----------
arch_by_sha = collections.defaultdict(list)
for d in os.listdir(A):
    fp = os.path.join(A, d, 'files.tsv')
    if os.path.isfile(fp):
        for x in csv.DictReader(open(fp), delimiter='\t'):
            arch_by_sha[x['sha256']].append((d, x['path']))
LOGNOTE = {
    'base-single-persona-fixed128-sanitized-v1.log': ('AutoDL 早期 Base fixed-128 首次尝试（ShopSimulator endpoint unavailable，无对应 runs 目录）', 'SULAB_ONLY'),
    'command-paste-error-20260929.txt': ('AutoDL 9-29 命令粘贴错误记录', 'SULAB_ONLY'),
    'mac-benchmark-test-5201.log': ('T-011 Mac 测速期间 sulab 上的 TEST 服务（5201）请求日志，11-19', 'SULAB_ONLY'),
    'shop_env_train_5100_sulab.log': ('Liger B admission 用 TRAIN 服务（5100）日志，11-20', 'SULAB_ONLY'),
    'shop_env_test_5200.log': ('TEST 服务 5200 日志（11-25 起追加，含 12-01 补评与停机）', 'NEW_IN_PROGRESS'),
    'sulab-grpo-direct-final-full-single_persona-seed1-from506.log': ('Direct NVIDIA 分片 evaluator 控制台（12-01）', 'NEW_IN_PROGRESS'),
    'sulab-sft025-full-single_persona-seed1.log': ('SFT-25 主段 evaluator 控制台（含 12-01 追加）', 'NEW_IN_PROGRESS'),
    'sulab-sft025-full-single_persona-seed1-from1090.log': ('SFT-25 分段 evaluator 控制台（含 12-01 追加）', 'NEW_IN_PROGRESS'),
    'sulab-sft050-full-single_persona-seed1.log': ('SFT-50 evaluator 控制台（含 12-01 追加）', 'NEW_IN_PROGRESS'),
}
lines = open(S + '/sulab_root_logs.txt').read().split('#LOGS\n')[1].strip().split('\n')
for l in lines:
    f, b, m, h = l.split('\t')
    hit = arch_by_sha.get(h)
    if hit:
        add(location='sulab:' + EVAL + '/logs', path=f, kind='log', files=1, bytes=b, mtime_latest=m,
            identity_purpose='运行控制台/服务日志', archive_unit=hit[0][0], release_tag=idx.get(hit[0][0], {}).get('release_tag', ''),
            release_asset=idx.get(hit[0][0], {}).get('release_asset', ''), compare_method='sha256_vs_files.tsv',
            compare_result='sha256 一致（' + hit[0][1] + '）', classification='IN_RELEASE_VERIFIED')
    else:
        purpose, cls = LOGNOTE.get(f, ('', 'SULAB_ONLY'))
        note = ''
        if cls == 'NEW_IN_PROGRESS' and f != 'shop_env_test_5200.log':
            note = '已备份到 yb sulab-partial-20261201（同大小）；旧版本在 t014 Release（较短前缀）' if 'sft' in f else '已备份到 yb sulab-partial-20261201'
        if f == 'shop_env_test_5200.log':
            note = 'sulab-services-20261125 Release 中 15,690,331 B 旧版经 head -c 比对为本文件字节前缀（sha a7b6b790…一致）；盘点时 16,064,036 B，22:01 已增至 16,253,275 B（重放试点在用 5200 服务）；本机尚无 12-01 副本'
        add(location='sulab:' + EVAL + '/logs', path=f, kind='log', files=1, bytes=b, mtime_latest=m, identity_purpose=purpose,
            compare_method='sha256（sulab 现算）', compare_result=h[:16] + '…；不在任何归档', classification=cls, note=note)

# ---------- 根目录脚本/日志 ----------
root_meta = {}
for l in open(S + '/sulab_root_logs.txt').read().split('#SHA')[0].strip().split('\n'):
    f, b, m = l.split('\t'); root_meta[f] = (b, m)
root_sha = dict(reversed(l.rstrip('\n').split('\t')) for l in open(S + '/root_sha.tsv'))
repo_sha = {}
for l in open(S + '/repo_sha.txt'):
    h, p = l.rstrip('\n').split('  ', 1); repo_sha.setdefault(h, p)
ROOTNOTE = {
    'direct-eval-obslog.bundle': ('12-01 部署 code-direct 用的 git bundle（624c921，已在 origin/closeout/direct-eval-obslog）', 'REBUILDABLE'),
    'external-files.sha256': ('12-01 部署时从学生 Release 复制的 TEST 外置资源哈希表（核对 20/20 一致）', 'NEW_IN_PROGRESS'),
    'fulltest_jobs.tsv': ('12-01 补评段表（四段，续跑断点）', 'NEW_IN_PROGRESS'),
    'run_fulltest_queue.sh': ('12-01 补评队列脚本（=仓库 scripts/sulab/run_fulltest_queue.sh）', 'NEW_IN_PROGRESS'),
    'run_fulltest_queue.log': ('12-01 补评队列日志（含 21:38 停机）', 'NEW_IN_PROGRESS'),
    'zh_core_web_sm-3.8.0-py3-none-any.whl': ('spaCy 公开模型 wheel（环境依赖）', 'REBUILDABLE'),
    'shop_agent.log': ('ShopSimulator Flask 请求日志（11-22～11-25，GRPO TRAIN 服务 cwd 输出）', 'SULAB_ONLY'),
    'environment-20261120.json': ('11-20 sulab 环境快照（与仓库 experiments/archive/environment*.json 均不同）', 'SULAB_ONLY'),
    'index-before-t014.json': ('t014 归档前的 archive index 备份', 'SULAB_ONLY'),
}
for f in sorted(root_meta):
    b, m = root_meta[f]
    h = root_sha.get(f, '')
    if f in ROOTNOTE:
        purpose, cls = ROOTNOTE[f]
        if f == 'run_fulltest_queue.sh' and h in repo_sha:
            purpose += '；sha 与仓库工作树一致'
        add(location='sulab:' + ROOT, path=f, kind='ops' if not f.endswith('.whl') else 'dependency', files=1, bytes=b,
            mtime_latest=m, identity_purpose=purpose, compare_method='sha256（sulab 现算）',
            compare_result=(h[:16] + '…') if h else '', classification=cls,
            note='已备份到 yb sulab-partial-20261201' if f in ('fulltest_jobs.tsv', 'run_fulltest_queue.sh', 'run_fulltest_queue.log') else '')
        continue
    hit = arch_by_sha.get(h)
    if hit:
        u = hit[0][0]
        add(location='sulab:' + ROOT, path=f, kind='ops', files=1, bytes=b, mtime_latest=m, identity_purpose='运维脚本/日志',
            archive_unit=u, release_tag=idx.get(u, {}).get('release_tag', ''), release_asset=idx.get(u, {}).get('release_asset', ''),
            compare_method='sha256_vs_files.tsv', compare_result='sha256 一致（' + hit[0][1] + '）', classification='IN_RELEASE_VERIFIED')
    elif h in repo_sha:
        add(location='sulab:' + ROOT, path=f, kind='code', files=1, bytes=b, mtime_latest=m, identity_purpose='脚本',
            compare_method='sha256_vs_git 工作树', compare_result='与仓库 ' + repo_sha[h] + ' 一致', classification='IN_GIT')
    elif f.endswith('.bundle'):
        add(location='sulab:' + ROOT, path=f, kind='code', files=1, bytes=b, mtime_latest=m,
            identity_purpose='历史部署用 git bundle', compare_method='按文件名/部署记录对应 commit',
            compare_result='对应 commit 均在 origin（3cde585/2e2d75c/a6fd326/9de457c/0377805/3d94916/c9e9657 已核对 git branch -r --contains）',
            classification='REBUILDABLE', note='未解包核对 bundle 内容；不必上传')
    else:
        add(location='sulab:' + ROOT, path=f, kind='ops', files=1, bytes=b, mtime_latest=m,
            identity_purpose='运维脚本/日志（未归档）', compare_method='sha256（sulab 现算）',
            compare_result=(h[:16] + '…；不在归档或仓库') if h else '', classification='SULAB_ONLY')

# ---------- 目录级其它条目（手工核对结果） ----------
for rec in json.load(open(S + '/extra_rows.json')):
    add(**rec)

with open(OUT + '/sulab_inventory.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(inv)

summ = collections.Counter()
summb = collections.Counter()
for r in inv:
    summ[r['classification']] += 1
    try: summb[r['classification']] += int(r['bytes'])
    except: pass
print('inventory rows', len(inv))
for k in summ: print(k, summ[k], summb[k])
