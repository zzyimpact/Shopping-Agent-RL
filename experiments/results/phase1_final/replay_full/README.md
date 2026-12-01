# WP02 §4 全量环境重放：E0 / E1 / E3（Phase I 收尾）

本次在 sulab 上重放了三个 full-test merged 运行的全部题目，每个运行 1343 题（E0 Base、E1 SFT、E3 GRPO-SFT-init）。驱动方式是 task_id 加最终尝试的逐轮 `visible_response`，校验项与[试点](../replay_pilot/README.md)相同。

**结果：3 × 1343 题全部通过校验，100%，没有不一致题。**

- 终局 status、步数、环境回显的动作序列、8 项指标，三个运行都是 1343/1343 一致。
- 逐轮输入 token 数：E0 16,764/16,764 轮相等，E1 11,290/11,290，E3 11,451/11,451。
- 4029 题全部判为**经验证可重建（replay-derived）**。不一致清单 `mismatches_replay_full_results.csv` 只有表头，0 行。

全程只用 CPU，没有调用模型。含 Observation 原文的重放输出只保留在 sulab，没有进仓库。

## 1. 方法

- **脚本**：`scripts/phase1_final/replay_episodes.py`，sha256 为 `5cba8896…`，sulab 上的副本与之相同；试点版另存为 `replay_episodes.pilot.py`（`e2bada1f…`）。调用序列、终止规则和分级规则与试点完全一致，见 [`../replay_pilot/README.md`](../replay_pilot/README.md) §1。
- **本次在试点基础上的改动**：
  - `run` 支持断点续跑：按 `(run, manifest_index, tag)` 跳过已写盘的题，并容忍写到一半的末行。
  - 加了 `--stop-file`：文件存在时，在下一题开始前退出，退出码 4。
  - 服务掉线时，该题不写盘，以退出码 3 退出，由驱动重启服务后续跑。
  - `compare` 支持多个重放文件流式读取，输出不一致清单（`mismatches_*`），并生成不含原文的派生表（§5）。
- **输入**：在 sulab 上对以下三个运行的 `eval/` 目录执行 `prepare --all`。这些文件的 sha256 与本机 `phase1-closeout/recv` 中的副本逐一相同。

  | 运行 | 目录 | episodes sha256 | responses sha256 |
  |---|---|---|---|
  | E0 | `runs/sulab-base-full-single_persona-seed1-merged` | `cfaaefdc…` | `5e721b27…` |
  | E1 | `runs/sulab-sft-full-single_persona-seed1-merged` | `d805ae23…` | `db919b4a…` |
  | E3 | `runs/sulab-grpo-sft-init-final-full-single_persona-seed1-merged` | `59a6faff…` | `c32ea8c4…` |

- **执行**：驱动脚本为 `run_full.sh`（终版）和 `run_full.v1.sh`（首版，差异见 §2）。重放进程设了 `CUDA_VISIBLE_DEVICES=""`，tokenizer 只做分词。全程串行、单会话。

## 2. 服务启停记录（时间取 sulab `date`，CST +0800）

| 时间 | 事件 |
|---|---|
| 22:07:48 | 预检：5200 无监听；没有评测、服务或训练进程 |
| 22:16:07 | 第 1 个驱动实例启动。它的预检、启动日志后来被第 2 个实例截断（见下一行）。从 pidfile 和重放记录可以确认：服务 PID 244892（starttime 12166700）；E0 #0 于 22:16:17 作为冷启动首题开始 |
| 22:19:44 | 本机上传命令遇到 SSH 超时，重试时又启动了第 2 个驱动实例。它在预检时发现“5200 已被占用”后立即退出，没有启动服务，也没有写任何重放数据。但它用 `>` 截断了 `full.log`，所以第 1 个实例此前写入的日志行丢失（文件开头有一段空字节，下载时已去除）。之后改为 `>>` 追加 |
| 22:38:28 | E0 完成，共 1343 题 |
| 约 22:41 | **JVM 崩溃 #1**：PID 244892 在 `jni_GetArrayLength` 处 SIGSEGV（即 EA-05 记录的 JVM 不稳定）。当时正在执行 E1 #193，该题没有写盘。第 1 个实例按 pidfile 确认进程已不存在后删除 pidfile，但 5 次重启都因端口仍被崩溃遗留的 TIME_WAIT 占用而失败。于是在 22:42:08 安全停下：health 不可达、pidfile 已删除、断点为 E0 1343 题、E1 193 题 |
| 22:43:19 | 修改驱动：重启前先等 5200 上的连接全部释放；最多重启 10 次。然后重新预检并启动，服务 PID 272908（starttime 12329698） |
| 22:43:27 | 从 E1 #193 续跑，这一题是冷启动 |
| 22:57:45 | E1 完成，开始 E3 |
| 23:08:35 | **JVM 崩溃 #2**：PID 272908 在执行 E3 #765 时崩溃，该题没有写盘 |
| 23:09:47 | 等端口释放后重启，第 1 次启动遇到已知的 “unexpected service command” 竞态，第 2 次成功：PID 296802。从 E3 #765 续跑，冷启动 |
| 23:17:03 | E3 完成。`eval_env.py stop` 输出 “Stopped owned TEST PID 296802; 5100 untouched” |
| 23:17:04 | health 不可达；`run/` 下只剩 `shop_env_test_5200.lock` 和他人的 5100 pidfile，**5200 pidfile 已删除** |
| 23:18:54 | 复查：没有驱动、重放、服务或评测进程，5200 无监听 |

完整驱动日志见 `sulab_full.log`。

**副作用**：两次崩溃时，JVM 在其工作目录 `code-sulab/` 下写了 `hs_err_pid244892.log` 和 `hs_err_pid272908.log`，各约 1.1 MB。同目录下早有历史评测留下的同类文件，这两个文件已保留，没有删除。服务访问日志照常追加到 `logs/shop_env_test_5200.log`。

**三道冷启动题**：E0 #0、E1 #193、E3 #765 都是服务启动后的第一题，重放结果都通过了校验。加上试点中的 1 题，共 4 题的冷启动重放与原始记录一致。这进一步说明 EV-16 中冷启动走 runtime 作用域这一点，不影响重放结果。

## 3. 逐运行一致率

`replay_full_results.csv` 是逐题表，共 4029 行、41 列。各运行的汇总见 `compare_summary.json`。

| 运行 | 题数 | status | 步数 | 回显动作 | 8 指标 | 逐轮 token 数 | 分级 |
|---|---|---|---|---|---|---|---|
| E0 | 1343 | 1343 | 1343 | 1343 | 1343 | 16,764/16,764 | 1343 题经验证可重建 |
| E1 | 1343 | 1343 | 1343 | 1343 | 1343 | 11,290/11,290 | 1343 题经验证可重建 |
| E3 | 1343 | 1343 | 1343 | 1343 | 1343 | 11,451/11,451 | 1343 题经验证可重建 |

**不一致清单**：没有任何一题落在“无法确认”或“无法重建”。`mismatches_replay_full_results.csv` 保留了表头，即使有不一致题也不会被丢弃。

**耗时**：各题重放用时之和为 57.3 分钟（E0 22.1、E1 17.3、E3 17.9）。墙钟从 22:16 到 23:17，其中含两次崩溃恢复和约 1 分钟的人工介入。

## 4. 目标商品曝光统计（失败题，即原始记录中 r_succ ≠ 1 的题）

“目标”指 `task_id` 对应的商品 ID。

| 运行 | 失败题数 | 目标从未出现在任何结果页 | 出现过但从未点击 | 点击过目标 | 购买了目标商品但仍失败 |
|---|---|---|---|---|---|
| E0 | 1205 | 242（**20.1%**） | 595（**49.4%**） | 368（30.5%） | 86（7.1%） |
| E1 | 979 | 195（**19.9%**） | 511（**52.2%**） | 273（27.9%） | 171（17.5%） |
| E3 | 964 | 203（**21.1%**） | 487（**50.5%**） | 274（28.4%） | 170（17.6%） |

补充说明：

- 所有失败题都至少看到过一个结果页，所以“从未出现”的题都确实做过搜索。
- 目标首次出现时的全局名次，三个运行的中位数都是 2。排在第 1 的占 37–41%，前 5 的占 73–74%，落在第 1 页的占 99.6% 以上。
- 成功题中，目标出现在结果页的有 E0 138/138、E1 364/364、E3 378/379。
- 按原始终止状态拆分，“出现过但从未点击”的失败题以 terminal_unsuccessful 为主，即买了别的商品：E0 216、E1 374、E3 338。E0 中 invalid_action（177）和 max_steps（164）也占很大比例。

**解读注意**：r_succ 按类目、属性、规格、价格四项判定，不按 ASIN 判定。所以存在“买了目标商品但规格没选对，仍然失败”的情况（见上表最后一列），也有 1 道成功题从未在结果页见过目标。曝光指标只是行为诊断的线索，不能当作成功的判据。

## 5. 派生表 `search_exposure.csv.gz`（不含原文）

共 43,337 行，各页面类型的行数如下：

| page_type | 行数 |
|---|---|
| item_detail | 22,249 |
| search_results | 8,006 |
| search_home | 6,430 |
| item_subpage | 4,042 |
| purchase_done | 2,610 |
| other | 0 |

详情页规格区解析失败的为 0。

### 字段定义

由 `replay_episodes.py compare --exposure-out` 生成，解析函数为 `parse_page` 和 `derive_episode`。

**行的粒度**：每题、每轮一行。第 k 行描述第 k 轮生成前模型看到的页面，以及该轮实际执行的动作。如果最后一步执行后环境还返回了页面（例如购买完成页、max_steps 的第 30 步之后），会追加一行 `is_final_observation=True`，这一行的 `action` 为空。如果该题在执行动作前就终止了（malformed、context_limit），最后一行的动作没有执行，也不追加最终页。

**解析前提**：`policy_observation` 的格式为 `页面文本 + "\n\n搜索功能是否可用: X" + "\n\n可点击的按钮: <JSON 列表>"`，页面文本按 `" [SEP] "` 切成段。

| 字段 | 定义 |
|---|---|
| `run`, `manifest_index`, `task_id`, `turn` | 身份字段。`turn` 从 1 开始 |
| `is_final_observation` | 是否为最后一步执行后追加的页面 |
| `page_type` | 按以下顺序判定：<br>1. 首段以 `Thank you for shopping` 开头：`purchase_done`<br>2. 有一段匹配 `^Page N (Total results: M)$`：`search_results`<br>3. 可点击按钮含 `buy now`：`item_detail`<br>4. 含 `< prev`：`item_subpage`（Description、Features、Reviews）<br>5. 搜索可用，且页面只有一段（首轮指令页）或首段为 `WebShop`（Back to Search 后的搜索首页）：`search_home`<br>6. 其他：`other` |
| `last_search_query` | 截至本轮之前最近一次 `search[...]` 的参数。这是模型输出，不是 Observation |
| `results_page`, `results_total` | 结果页的页码 N 和总结果数 M |
| `n_results`, `result_ids` | 结果页中的商品 ID：取可点击按钮列表，去掉 `back to search`、`next >`、`< prev` 后，按出现顺序排列，以空格分隔 |
| `target_in_results`, `target_rank_in_page` | 目标商品（等于 `task_id`）是否在本页出现，以及在本页的名次（从 1 开始） |
| `target_rank_global` | `(results_page-1)×20 + 页内名次`。每页 20 条，已核对：所有结果页的条数都 ≤ 20 |
| `on_detail_page` | 当前页是否为 `item_detail` |
| `detail_product_id` | 当前详情页或子页对应的商品 ID。页面文本里没有这个 ID，按导航推断：在结果页点击某个结果 ID 后，置为该 ID；遇到 `search`、`back to search`、或在详情页点 `< prev`（回到结果页）时清空；在子页点 `< prev` 回到详情页时保持不变 |
| `detail_is_target` | `detail_product_id` 是否等于 `task_id` |
| `option_groups` | 详情页的规格组，格式为 JSON `{组名: 可选值个数}`。规则：取 `< Prev` 段之后、首个以 `价格:` 开头的段的前一段（商品标题）之前的各段；某段的小写形式在可点击按钮里，就是当前组的可选值，否则就是新的组名。定位失败时为空 |
| `selected_options` | 进入本轮之前已选的规格，格式为 JSON `{组名: 值}`。页面文本里不标注已选状态，所以按动作推断：在详情页点击某个组内的可选值，就记为该组的已选值，后选覆盖先选；换商品、搜索或返回时清空 |
| `action`, `action_clicks_target` | 本轮环境回显的动作，以及该动作是否为 `click[<task_id>]` |

**题级曝光列**：在 `replay_full_results.csv` 中，以 `exp_` 为前缀。

| 列 | 定义 |
|---|---|
| `exp_target_ever_in_results` | 目标是否在任一结果页出现过 |
| `exp_target_first_rank_global` | 目标首次出现时的全局名次 |
| `exp_target_ever_clicked` | 是否在结果页上点击过目标 ID |
| `exp_target_shown_not_clicked` | 目标出现过，但从未被点击 |
| `exp_target_detail_visited` | 是否进入过目标商品的详情页 |
| `exp_purchased_id` | 购买完成页中 `Purchased [SEP] asin [SEP] <ID>` 的 ID |
| `exp_n_search_actions` | 搜索动作次数 |
| `exp_n_result_pages_seen` | 看过的结果页数 |
| `exp_distinct_ids_seen` | 看到过的不同商品 ID 数 |
| `exp_max_page_size` | 单个结果页的最大条数 |

`orig_r_succ_is_fail` 取自原始记录：`r_succ` 不等于 1 即为失败题。

**不含原文**：表中只有商品 ID、页码与名次、页面类型、规格组名及可选值个数、已选规格值（取自页面上的按钮文字）、环境回显动作和模型的搜索词。没有商品标题、价格、店铺、Observation 全文等页面原文。

**可复现**：在 sulab 上执行下面的命令即可重新生成本表。也可以对任何带 `observation_before` 的重放输出运行同一命令。

```bash
replay_episodes.py compare --input full/inputs/input_E{0,1,3}.jsonl \
  --replay full/replay_E{0,1,3}.jsonl --out-dir full/cmp \
  --results-name replay_full_results.csv --exposure-out full/cmp/search_exposure.csv.gz
```

## 6. 局限

- **结论只适用于 sulab**：与试点相同，本结论只覆盖在 sulab 上跑的评测，没有用哈希核对 catalog 和索引（EV-08）。
- **历史题是间接验证**：历史题没有 Observation 原文，判定依据是 token 数逐轮相等，再加上终局和回显动作一致。这是必要条件，不是充分条件。方法本身的可靠性，由试点中 Direct 427/427 轮逐字一致来支撑。
- **派生字段的推断**：`detail_product_id` 和 `selected_options` 是按导航和动作推断的，因为页面文本里既没有标注当前商品 ID，也没有标注已选规格。如果服务端的规格状态与这里的推断规则不同（例如选中后又换了规格），这两列可能有偏差。`target_rank_global` 假定每页 20 条，已核对所有结果页的条数都 ≤ 20。
- **曝光判定只看 ASIN**：曝光只认目标 ASIN，不考虑同款的其他 ASIN。
- **JVM 崩溃**：本次重放中 JVM 崩溃了两次，与 EA-05 一致。崩溃发生的那道题没有写盘，重启后续跑，并逐题记录了 `cold_start`。
- **数据位置**：重放原文（含 Observation 全文）放在 sulab `~/yanhongfei/shop-rl/replay-pilot-20261201/full/`，三个文件共约 84 MB：
  - `replay_E0.jsonl`：sha256 `a356a130…`
  - `replay_E1.jsonl`：`92ac3fbc…`
  - `replay_E3.jsonl`：`fbaf5fbd…`

  同目录下还有 `inputs/`、`cmp/` 和进度日志。这些文件不进仓库，后续归档可按 sulab → jensen 的路径传输。

## 7. 本目录文件

| 文件 | 内容 |
|---|---|
| `replay_full_results.csv` | 逐题校验与分级，含题级曝光列 `exp_*` |
| `mismatches_replay_full_results.csv` | 不一致题清单（本次为 0 行，只有表头） |
| `search_exposure.csv.gz` | 逐轮派生表，不含原文 |
| `compare_summary.json` | 各运行的汇总计数 |
| `run_full.sh`、`run_full.v1.sh` | 驱动脚本（终版 / 首版） |
| `sulab_full.log` | 驱动日志（已去除截断留下的空字节） |
