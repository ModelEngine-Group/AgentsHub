# 更新记录

## v1.0.0 (2026-12-07)

- 完成「全流程项目开发工作室」初版：1 个主控调度智能体 + 4 个子智能体（需求与架构、核心开发、安全与规范审查、测试与文档），汇总在单个 `agent.json` 中支持一键导入。
- 实现零第三方依赖的 `mcps/dev_engine/` 规则内核与 `dev_workflow_mcp.py`（9 个只读工具，默认 HTTP 端口 `8776`，带 `--selftest` 自检）。
- 整理 `knowledge/` 下 8 篇 `DEV-xx-xx` 编号工程文档与 `skills/dev-workflow-playbook.zip` 技能包。
- 补齐 30 个单元测试（含知识库标题防漂移校验和 `agent.json`/zip 结构校验）、12 条回归评估用例（`evaluation/cases.json`）及 3 份运行样例。
