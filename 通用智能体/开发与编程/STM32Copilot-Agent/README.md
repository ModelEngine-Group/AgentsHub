# STM32Copilot

面向 STM32 + Keil MDK 工程的嵌入式固件多智能体协作系统。主控按四条工作流调度四个专业子智能体，所有结论必须带 MCP 工具证据，写盘严格两步确认。

## 架构

```
主控 stm32_copilot
  ├── hw_expert      外设配置、时钟计算、SVD 位域核验、软硬件测点
  ├── firmware_dev   工程导览、C 代码起草、受控写盘、新源文件挂接
  ├── rt_reviewer    中断阻塞、ISR 共享变量竞态、栈与内存预算
  └── build_diag     .uvprojx 编译集、构建日志与 map、真实构建、修错循环
          │
          │  MCP（Streamable HTTP，19 工具）
          ▼
  mcps/stm32copilot/  工具层 + HTTP 适配层
```

| 角色 | name | 工具数 |
|---|---|---|
| 固件总控 | `stm32_copilot` | 0（只调度子智能体） |
| 外设与硬件抽象专家 | `hw_expert` | 5 |
| 固件开发与移植工程师 | `firmware_dev` | 10 |
| 实时性与健壮性审查员 | `rt_reviewer` | 4 |
| 构建与验证诊断专家 | `build_diag` | 8 |

### 依赖 Agent

主控通过 Nexent 的 `managed_agents` 关系挂载 4 个子智能体（导出文件中为 `[4, 5, 6, 7]`，导入新环境后由平台重新分配 ID）：

| 依赖 Agent | 导出 ID | 职责 | 是否可独立对话 |
|---|---:|---|---|
| `hw_expert` | 4 | 外设配置、时钟计算、SVD 位域核验、软硬件测点 | 是 |
| `firmware_dev` | 5 | 工程导览、C 代码起草、受控写盘、新源文件挂接 | 是 |
| `rt_reviewer` | 6 | 中断阻塞、ISR 共享变量竞态、栈与内存预算 | 是 |
| `build_diag` | 7 | `.uvprojx` 编译集、构建日志与 map、真实构建、修错循环 | 是 |

### 四条工作流

- **A 受控写码 / 驱动移植**：硬件前置条件 → 起草 plan → 对抗审查 → 用户确认 → apply
- **B 工程定向体检**：多子智能体并行扫描，冲突处显式呈现
- **C 软硬件边界排障**：先证伪已核实项，再按实测成本排序
- **D 单点轻量查询**：单路由给 `hw_expert`，禁止过度调度

## 19 个 MCP 工具

| 类别 | 工具 |
|---|---|
| 工程画像 | `init_project_profile`、`manage_workspace_dirs`、`list_project_structure` |
| 源码读取 | `read_source`、`get_symbol` |
| 硬件与计算 | `inspect_hardware_config`、`query_svd`、`calc_embedded_math` |
| 构建与诊断 | `read_build_log`、`check_static_rules`、`run_keil_build`、`start_fix_loop`、`continue_fix_loop` |
| 受控写盘 | `plan_source_edit`、`apply_source_edit`、`rollback_source_edit`、`plan_register_keil_source`、`apply_register_keil_source` |
| 资料检索 | `search_official_docs` |

只读 12 个，写盘 7 个。

## 依赖准备

工具层在 `mcps/stm32copilot/`，需要先启动为 HTTP 服务，Nexent 才能作为远程 MCP 接入。

```bash
cd mcps/stm32copilot
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe http_bridge.py
```

默认监听 `0.0.0.0:9600`，MCP 端点 `http://127.0.0.1:9600/mcp`。详见 `mcps/stm32copilot/README.md`。

## 导入智能体

1. Nexent「智能体 → 导入」选择 `agent.json`。
2. **导入后重选模型**：`model_ids` 是导出机器的 ID，跨环境不通用。
3. 平台「MCP 服务」新增：URL 填 `http://host.docker.internal:9600/mcp`，不要填 `127.0.0.1`（后端在容器内）。
4. 目标工程根放 `.stm32_copilot.yaml`（参考 `eval/fixture_project/.stm32_copilot.yaml`），按实际路径改 `root_dir` 与 `svd_path`。

## 验收

`eval/` 下有可复现的最小 Keil 工程（STM32H743VITx + HAL）和验收脚本。`stm32h7xx_it.c:8` 故意放 `HAL_Delay(1)`，用于触发 `isr_blocking`。

| 用例 | 结果 |
|---|---|
| 查 TIM1 BDTR MOE 位与绝对地址 | 通过：bit15 / `0x40010044` |
| 实时性 + 构建产物双维度体检 | 通过：3 个子智能体，6 次工具调用 |
| 中断阻塞审查 | 通过：`stm32h7xx_it.c:8` 命中 `isr_blocking` |
| 构建日志 Flash/RAM | 通过：Flash 42 972 B / RAM 28 296 B |
| 受控改码（只出 plan） | 通过：`plan_id` 生成，diff 正确，未落盘 |

详见 `eval/验收表.md`。

## 使用示例

### 1. 单点查询：查寄存器位域

```
工程根目录是 <工程绝对路径>。TIM1 的 BDTR 寄存器 MOE 位在第几位，绝对地址是多少？
```

主控按工作流 D 只调度 `hw_expert`，后者调用 `query_svd`，回答带 SVD 原文：

> MOE 位于 bit15（位宽 1），BDTR 绝对地址 `0x40010044`。

### 2. 工程体检：多子智能体并行

```
工程根目录是 <工程绝对路径>。从实时性风险和构建产物两个角度体检这个工程，各给出工具证据。
```

主控并行调度 `rt_reviewer` 与 `build_diag`，汇总时保留两方证据；冲突处开“专家分歧与权衡建议”小节。

### 3. 受控改码：先给计划不落盘

```
把 Core/Src/main.c 主循环里的 HAL_Delay(500) 改成 HAL_Delay(1000)。先只生成修改计划给我看 diff，不要落盘。
```

`firmware_dev` 先 `read_source` 确认行号，再 `plan_source_edit` 生成计划，返回 `plan_id` 与 unified diff；确认后才进入 `apply_source_edit`。

## 已知限制

1. **平台 `history` 字段**：调用 `/api/agent/run` 时不带 `history` 会 500，脚本调用需传 `"history": []`（平台前端会传）。
2. **工程路径**：MCP 工具在宿主机执行，子智能体必须原样传 Windows 绝对路径，不能改写成容器内 `/mnt/nexent/...`。
3. **知识库范围**：`knowledge/processed/` 带 10 个核心章节（约 1.2 MB），覆盖 TIM1/TIM8、RCC、GPIO、SYSCFG、NVIC、EXTI、DMA、DMAMUX、FLASH 与 Cortex-M7 外设；其余章节需自行切分，方法见 `knowledge/README.md`。未收录的章节按 L2/L3 降级。
4. **真实构建**：`run_keil_build` 需要本机 Keil UV4 与许可证，验收中的构建日志用例是静态日志解析，不是真实编译。

## 目录

```
agent.json              导出的 1+4 智能体树（5 个 agent）
README.md               本文件
CHANGELOG.md            版本记录
LICENSE                 MIT
config/.env.example     环境变量模板
mcps/stm32copilot/      19 工具实现 + Streamable HTTP 适配层 + 冒烟测试
eval/                   样例工程、验收脚本、验收表、能力矩阵、验收报告
knowledge/              10 个核心章节 + 索引 + 清单 + 切分说明
```
