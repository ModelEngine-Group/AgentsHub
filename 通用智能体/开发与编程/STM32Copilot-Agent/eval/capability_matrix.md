# 智能体能力评估矩阵

- 生成时间：2026-12-02
- 平台：Nexent v2.7.0（Docker，`http://localhost:3000`）
- 模型：`qwen3.8-flash`（导出时 `model_ids=[20]`，导入新环境需重选）
- 检查项：7
- 通过：7
- 部分：0
- 失败：0

## 明细

| # | 能力 | 状态 | 关键指标 | 证据 |
|---|---|---|---|---|
| 1 | 寄存器位域精确核验 | `pass` | `query_svd` 返回 `TIM1/BDTR/MOE`：`bit_offset=15`、`bit_width=1`、`absolute_address=0x40010044` | `eval_case1.json` |
| 2 | 多子智能体并行体检 | `pass` | 3 个子智能体（`rt_reviewer`×2 + `build_diag`）、6 次工具调用、1 个阻断项、构建 0 error / 0 warning | `eval_case2.json` |
| 3 | 中断阻塞对抗审查 | `pass` | `check_static_rules` 命中 `Core/Src/stm32h7xx_it.c:8`，`rule_id=isr_blocking`、`severity=error`、`fingerprint=8761a9d0e6f1` | `eval_case3.json` |
| 4 | 构建日志与内存解析 | `pass` | `read_build_log` 原文 `Code=41236 RO-data=1204 RW-data=532 ZI-data=27764`；推导 Flash `42972 B`、RAM `28296 B` | `eval_case4.json` |
| 5 | 受控改码（plan/apply 分离） | `pass` | `plan_source_edit` 生成 `plan_id=1f97e17a`，`main.c:21` diff 仅 `HAL_Delay(500)→HAL_Delay(1000)`；全程无 `apply_source_edit`，文件实测未变 | `eval_case5.json` |
| 6 | MCP 协议与工具契约 | `pass` | 19 工具全部导入；`inputSchema` 与 registry 逐项一致；`readOnlyHint` 只读 12 / 写盘 7 | `../mcps/stm32copilot/smoke_test.py` 输出 |
| 7 | 安全边界 | `pass` | `path_guard` 拒绝 `..`、绝对路径、黑名单目录；写盘仅限 USER CODE 块与白名单目录；`apply_source_edit` 前二次校验 SHA-256 | `../mcps/stm32copilot/mcp_server/core/path_guard.py`、`tools/safe_editor.py` |

## 边界说明

- `pass` 表示当前平台运行结果与仓库产物能直接证明该能力存在。
- `partial` 表示有入口或部分证据，但不足以作为完整完成声明。
- `fail` 表示证据不足或与要求冲突。

## 未覆盖项

| 项 | 原因 |
|---|---|
| 真实 Keil 构建（`run_keil_build`） | 需要本机 Keil UV4 与许可证；验收中的构建用例是日志解析，不是真实编译 |
| `search_official_docs` 的 L2 联网检索 | 工具按设计不联网，只返回受限官方入口 |
| 多轮对话中的记忆与偏好 | 平台记忆索引依赖 embedding 服务，当前环境未配置 |
