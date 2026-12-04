# 最终验收报告

- 生成时间：2026-12-02
- 总体结论：**通过**
- 验收环境：本机 Windows + Docker Desktop，Nexent v2.7.0（13 个容器）
- 验收模型：`qwen3.8-flash`（千问兼容接口）
- MCP 服务：`http://host.docker.internal:9600/mcp`，19 工具

## 环境

| 项 | 值 |
|---|---|
| Nexent 版本 | v2.7.0 |
| Web 入口 | `http://localhost:3000` |
| 租户 | `modelengine`（`db741f04-4d33-40d9-b753-35aa8159de59`） |
| 智能体 | 主 `stm32_copilot`(8) + 子 `hw_expert`(4) / `firmware_dev`(5) / `rt_reviewer`(6) / `build_diag`(7) |
| MCP 记录 | `stm32copilot`，19 工具，status=available |
| 样例工程 | `eval/fixture_project/`，STM32H743VITx + HAL，`stm32h7xx_it.c:8` 含 `HAL_Delay(1)` |

## 执行步骤

| 步骤 | 状态 | 说明 |
|---|---|---|
| 启动 MCP 适配层 | 通过 | `http_bridge.py` 监听 `0.0.0.0:9600`，`/health` 返回 19 工具 |
| Nexent 注册 MCP | 通过 | `POST /api/mcp/add`，平台识别 19 个工具名 |
| 装配 1+4 智能体 | 通过 | 4 子智能体先建，主控 `related_agent_ids=[4,5,6,7]` |
| 准备样例工程 | 通过 | `.stm32_copilot.yaml` 配 SVD 与写盘白名单 |
| 跑 5 个验收用例 | 通过 | 见下表 |
| 导出 agent.json | 通过 | 5 个 agent，关系字段 `managed_agents=[4,5,6,7]` |

## 验收结果

| # | 用例 | 预期调度 | 结果 | 关键证据 |
|---|---|---|---|---|
| 1 | TIM1 BDTR MOE 位与绝对地址 | `hw_expert` | 通过 | `bit_offset=15`、`absolute_address=0x40010044` |
| 2 | 实时性 + 构建产物双维度体检 | `rt_reviewer` + `build_diag` | 通过 | 3 子智能体、6 工具、1 阻断项、0 error |
| 3 | 中断阻塞审查 | `rt_reviewer` | 通过 | `stm32h7xx_it.c:8` `isr_blocking`，fingerprint `8761a9d0e6f1` |
| 4 | 构建日志 Flash/RAM | `build_diag` | 通过 | Flash 42 972 B / RAM 28 296 B |
| 5 | 受控改码（只出 plan） | `firmware_dev` | 通过 | `plan_id=1f97e17a`，diff 正确，未落盘 |

逐项判定口径与原始流见 `验收表.md`、`eval_case1~5.json`。

## 平台问题（已在调用侧规避）

1. `/api/agent/run` 请求不带 `history` 字段时返回 500（`save_conversation_user` 迭代 `None`）；验收脚本显式传 `"history": []`。
2. 子智能体在容器内运行，容易把 `project_root` 改写成 `/mnt/nexent/...`；提示词已加“禁止改写工程路径”硬约束。
3. MCP 适配层进程被会话回收后，平台对话报 `ConnectError('All connection attempts failed')`；验收脚本改为自拉起、跑完终止。

## 已知限制

- **真实构建未跑**：`run_keil_build` 需要本机 Keil UV4 与许可证，本次只验证了日志解析与 mock 构建。
- **知识库范围**：只带 10 个核心章节，其余章节按 `knowledge/README.md` 自行补齐。
- **模型依赖**：验收用免费额度模型，额度耗尽会返回 403 `insufficient_quota`，需换模型。
