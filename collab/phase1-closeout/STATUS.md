# Phase I Closeout — Persistent Work State

> 初始模板；尚未进行老师 Agent 接收、运行或审计。主 Agent 启动后更新此文件，或将此处链接到现有等效协作看板。以下占位内容不是实验事实。

## 1. Current checkpoint

| Field | Value |
|---|---|
| Last updated (with timezone) | 待填写 |
| Coordinator / session | 待填写 |
| Repository commit / active branches | 待填写 |
| Latest student handoff document / release | 待定位 |
| Authorized GPUs / time window | 待老师明确确认 |
| Active run directories / monitoring entry | 待填写 |
| Next concrete action | 阅读 README 与工作包，接收最新资产，确认资源及启动条件 |
| Blocking decisions | 待确认 |
| Final report / artifact index | 待生成 |

## 2. Work packages

状态建议：`TODO` / `IN_PROGRESS` / `BLOCKED` / `READY_FOR_REVIEW` / `DONE`。只有符合验收、存在可定位证据时才标为 DONE。主 Agent 可以进一步拆解任务、安排子 Agent 或调整非强制顺序。

| ID | Work package | Owner | Status | Evidence / next action |
|---|---|---|---|---|
| WP01 | 接收资产与剩余正式实验 | TBD | TODO | 最新交接、实际结果与 GPU 授权 |
| WP02 | 工程与数据审计 | TBD | TODO | 待定位代码及原始数据 |
| WP03 | 实验分析与研究结论 | TBD | TODO | 依赖最终结果及审计证据 |
| WP04 | Agent 诊断与 Phase II 建议 | TBD | TODO | 依赖轨迹与配对数据 |
| WP05 | 报告、复现和完整资产交接 | TBD | TODO | 归档可随各阶段持续进行 |

## 3. GPU job registry

启动前登记；接管时先验证实际进程和分片，防止重复启动。范围使用真实全局序号和任务 ID 清单，不默认所有历史结果为连续前缀。

| Job / model | Run identity | GPU / UUID | Assigned task set | Completed valid | Process / log | Status / ETA / last check |
|---|---|---|---|---|---|---|
| 待登记 | — | — | — | — | — | — |

## 4. Evidence / decision / blocker log

只追加重要决定或修订记录，避免覆盖历史事实。登记真正需要资源所有者或学生批准的事项；其它工作可以继续。

| Date/time | ID / work package | Fact / decision / blocker | Evidence | Impact / owner / next action |
|---|---|---|---|---|
| 待登记 | — | — | — | — |

## 5. Sub-agent and session handoff

每次结束一个会话或子任务时至少保存：

- 已完成的实际工作及证据；
- 未完成任务、下一条可执行命令、实际路径和运行状态；
- 做过的代码/数据变更、commit、实验影响；
- 已验证及未验证的结论、需主 Agent 复核的问题；
- 新增资产与预计归档位置。

不得把大段原始轨迹复制进状态文件。用稳定文件引用、记录 ID、commit 和 hash 指向证据即可。

## 6. Final acceptance

| Gate | Status | Evidence / remaining issue |
|---|---|---|
| G1 实验执行 | TODO | — |
| G2 实验可信度 | TODO | — |
| G3 工程与数据审计 | TODO | — |
| G4 研究分析 | TODO | — |
| G5 行为诊断 | TODO | — |
| G6 下一阶段建议 | TODO | — |
| G7 可复现交付 | TODO | — |
| G8 资产发布 | TODO | — |
| G9 学生实际接收 | TODO | — |

最终必须区分老师侧任务完成、资产已发布、学生接收待确认、以及项目实际完成验收的状态。
