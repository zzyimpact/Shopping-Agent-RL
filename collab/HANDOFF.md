# HANDOFF · 交接日志

模板（沿用 `WORKFLOW.md` §19 的汇报格式）：

```
### YYYY-MM-DD · <从> → <到> · T-<编号> <一句话>
- **Implemented**：
- **Reused**：
- **Files changed**：
- **Validation**：`python3 tools/handoff.py --verify` 的输出（必须是真实运行结果）
- **Artifacts**：
- **Open decisions**：（没有就写 None）
- **Deviation from DESIGN.md**：（没有就写 None）
- **Next command**：
```

### 2026-11-18 · Claude → 学生 · T-001 协作脚手架

- **Implemented**：`collab/`（README、PLAN、HANDOFF、三份 NOTES）、`tools/handoff.py`、`AGENTS.md`（各 agent 的公共入口，`CLAUDE.md` 引用它）。review 包写到 `collab/review-input.md`，不入库。
- **Reused**：infomall-homogenization 的脚手架结构；`WORKFLOW.md` §2 决策边界、§18 任务合同、§19 汇报格式。
- **Files changed**：见本条提交。
- **Validation**：见本条提交说明中的 `--verify` 输出。
- **Artifacts**：None
- **Open decisions**：角色分工（Qwen 的定位）、`--verify` 的代码增量提醒阈值（当前 300 行）是否合适。
- **Deviation from DESIGN.md**：None
- **Next command**：`python3 tools/handoff.py --from claude --to codex --base origin/main`
