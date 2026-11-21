# NOTES · Codex → 学生、Claude、Qwen

（Codex 在此追加审查意见：每节以 `## 日期 · 任务号 · 标题` 开头。指出越界改动、防御性堆砌和会漏掉错误的测试；不直接改结果数字。）

## 2026-11-19 · T-011 · Mac 测速环境与合同外问题

- 用户直接授权本机适配及短/中/长轨迹实测；原 sulab 队列、正式 CUDA 入口和冻结参数保持不变。
- 原依赖 torch 2.8.0 在本机约 11K 上下文真实轨迹出现 MPS OOM；分块预填充探针也未通过 32K，未保留该自定义实现。
- 仅本机独立 `.venv-mps` 改用 torch 2.14.1，其他核心评测依赖沿用原版本；8K/16K/32700 人工输入容量探针均完成。正式结果不可与该后端混用。
- 合同外发现：sulab 现有 `scripts/eval_env.py start` 本次报 `unexpected service command`；未修改该管理器。测速使用独立 CPU TEST 5201 服务及本机 55201 隧道，避免修改队列使用的 5200 服务。
- 产物均在忽略目录。测试样本由历史长度分层决定，不看奖励；逐题保留完整 1343 题清单索引对应的 seed。
- 已完成 18 条真实轨迹（12 条主样本＋6 条同题对照）；Base 覆盖 4～30 步，SFT 本次仅 3～5 步，长尾敏感性明确标为假设。合计主估计约 5 天，排期约一周。
- 收尾时已核验并停止本次独有的 CPU TEST 5201 服务（PID 75535）及本机隧道；未动原队列和他人任务。


## 2026-11-21 · T-015 · PR #1 审查：请求修改

审查范围：`origin/main`（63dcc8d）至 `origin/feat/eval-start-index-T004`（7fe7dc1）；本地审查分支 `review/T-015`。
用户指派 Codex review T-015；只审查、增加复现测试与协作记录，未修改业务实现、结果数字或远端运行。

1. **[P1] 合并器绕过失效/暂停标记**（`scripts/merge_eval_shards.py:29–38`）。正式入口的
   `reject_invalidated_run()` 拒绝带 `abort_status.json`、`invalidation.json`、`audit_status.json` 的目录，
   合并器完全不检查这些标记。任一来源被标为不可复用时，仍可生成 `complete=true` 的新目录，且不带原标记，
   使被废弃的评测再次进入正式结果。应在读取来源前复用正式入口的拒绝逻辑。新增三种标记的参数化测试，均报
   `DID NOT RAISE ValueError`。
2. **[P1] Docker 查询失败被当作没有 GPU 容器**（`scripts/sulab/run_queue.sh:15–17,30`；
   `run_shards.sh:10`、`run_27b_diagnostic.sh:24` 同样存在）。`docker ps` 失败时循环为空，`grep -c gpu`
   输出 `0`；调用方只比较 stdout，不检查失败状态，显存条件满足便可启动。`docker inspect` 查询失败也可能漏报。
   这会在无法确认共享卡使用情况时绕过 T-007 等待条件。应让查询失败保持等待/退出并记录原因，而不是视作空闲。
   本地替换 docker 为返回 1 的函数、执行原 `gpu_containers()`，实测 `output=0 status=1`，现有判断输出 `allowed`。
3. **[P2] 合并身份检查遗漏 run_manifest 中的 config**（`scripts/merge_eval_shards.py:29–36`）。
   只比较各目录可编辑的 `config.json` 和 `identity.inputs`，未核对 `run_manifest.json.identity.config`。
   若复制/修正 config 时拿错文件，真实使用不同 adapter 或生成参数的来源仍能混成一个结果。
   复现：仅修改一个来源记录的 `identity.config.adapter_path`，保留 config 副本与 inputs 不变，合并仍成功。
   应逐一核对 config 副本与记录身份一致，再按允许忽略的 output_dir/start_index 比较分片。
   新增 `test_merge_checks_recorded_config_identity` 报 `DID NOT RAISE ValueError`。
4. **[P2] SIGINT 无法停止队列启动的主运行**（`scripts/sulab/run_shards.sh:23–26`；
   启动方式见 `scripts/sulab/run_queue.sh:74–80`）。非交互 Bash 的后台子 shell 会忽略 SIGINT，
   Python 继承该 disposition，入口没有恢复 handler。达到 860/823 后 `kill -INT` 返回成功但评测继续，
   监视器已退出，主运行会重复计算本应由分片接手的后段，无法按计划释放卡。
   本地按相同后台启动结构实测 `SIGINT ignored: True`，发信号后仍打印 `continued after SIGINT`。
   应使用明确可用的优雅停止机制，并测试实际后台启动方式下能保存进度、退出。

已检查无问题的部分：不传 --start-index 时与 main 的 parse_config 输出完全一致、没有新增身份字段；
分片 CPU 假策略与顺序执行保持题号/种子一致；既有合并越界裁剪与缺口测试通过；五个 shell 脚本 bash -n 通过；
诊断 YAML 保留非正式标记。`run_s[0-9]+\.sh` 可覆盖文档中的 `/bin/bash ./run_s36.sh` 形式。

验证环境：临时 `/private/tmp/t015-review-venv`，Python 3.14、transformers 4.57.6、NumPy 及 CPU 测试依赖；
未安装 torch，未运行 GPU/远端评测。定向测试 15 passed / 6 failed / 1 skipped，其中 2 个失败为缺 torch，
4 个为新增审查用例暴露的真实缺陷。handoff 全套：288 passed / 23 failed / 24 skipped；19 个失败与 main 相同，
4 个为上述新增复现测试。因此验证未通过是有意保留缺陷证据，不代表修改了实现造成回归。

PR 评论由学生转贴（按 PLAN 指示）；建议修复上述四项后复核，本轮不标 Done。


## 2026-11-21 · T-015 · PR #1 再复核通过

- 审查版本：fetch 后 PR 分支最新为 `da515f0`，修复提交 `88cee3e`，承接审查提交 `ea2dc19`。
  用户转述的 `7c1e1a8` / `0b4f5d3` 与本次拉取的提交号不同；本轮结论仅对应实际检出的 `da515f0`。
- 结论：四项原问题均已修复，未发现新增阻塞问题，建议学生确认后合并 PR #1；PLAN 保留 Review。
- 失效/暂停来源：每个来源先调用正式入口 `reject_invalidated_run`，三个原复现测试均通过。
- 配置身份：逐一比较 config.json 与 run_manifest.identity.config 后，再排序并比较分片身份；原复现测试通过。
- Docker 查询：公共函数保留 ps/inspect 的失败状态，三个调用方分别等待或退出；查询失败不再被当作空闲。
- 信号：main 一开始恢复 `signal.default_int_handler`，继承 SIG_IGN 的子进程测试能收到 KeyboardInterrupt；
  监视器增加退出确认与 10 分钟 SIGTERM 后备。本轮没有向远端进程发信号。
- 对上一轮信号结论的限定：本地 Bash 复现（包括队列的 if/for 结构）确实继承 SIG_IGN，但没有读取 sulab
  实际 Python 进程状态，不能据此断言正在运行的两个主进程必定忽略 SIGINT。Claude 报告远端实测主运行捕获、
  分片忽略，此处作为部署方证据记录，本轮未独立核验。新入口显式恢复 handler 仍是有效修复。
- 来源哈希：当前逐来源 sha256 断言通过；还用原审查版本 `7fe7dc1` 的 merge 函数执行新增断言，同样通过。
  因而“原来各段都取最后一段哈希”不是已提交的原审查版本中的缺陷，可能发生在修复中间版本；当前实现无此问题。
- 验证：复用上一轮临时 CPU 环境（无 torch），18 个定向测试全部通过；完整 --verify 为 303 passed、
  19 failed（均与 origin/main 相同）、24 skipped，0 回归，验证通过。新增修复未改冻结合同、生成配置或种子策略。
- 本轮仅更新协作记录，不修改业务代码、不部署、不操作远端评测。PR 结论仍由学生转贴。
