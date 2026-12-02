# STM32Copilot MCP 服务

19 个面向 STM32 + Keil MDK 工程的只读/受控写盘工具，通过 Streamable HTTP 暴露，供 Nexent 作为远程 MCP 接入。

## 启动

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe http_bridge.py
```

默认监听 `0.0.0.0:9600`，端点 `http://127.0.0.1:9600/mcp`，健康检查 `/health`。

工具代码在同目录 `mcp_server/`，适配层优先从同目录加载，无需额外配置。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `STM32COPILOT_MCP_HOST` | `0.0.0.0` | 监听地址；Nexent 容器经 `host.docker.internal` 访问宿主机 |
| `STM32COPILOT_MCP_PORT` | `9600` | 监听端口 |
| `STM32COPILOT_MCP_TOKEN` | 空 | 设置后除 `/health` 外必须带 `Authorization: Bearer <token>` |

## Nexent 注册

平台「MCP 服务」新增，URL 填：

```
http://host.docker.internal:9600/mcp
```

不要填 `127.0.0.1`——Nexent 后端在容器内。

## 工具清单

| 类别 | 工具 |
|---|---|
| 工程画像 | `init_project_profile`、`manage_workspace_dirs`、`list_project_structure` |
| 源码读取 | `read_source`、`get_symbol` |
| 硬件与计算 | `inspect_hardware_config`、`query_svd`、`calc_embedded_math` |
| 构建与诊断 | `read_build_log`、`check_static_rules`、`run_keil_build`、`start_fix_loop`、`continue_fix_loop` |
| 受控写盘 | `plan_source_edit`、`apply_source_edit`、`rollback_source_edit`、`plan_register_keil_source`、`apply_register_keil_source` |
| 资料检索 | `search_official_docs` |

## 冒烟测试

```bash
.venv/Scripts/python.exe smoke_test.py
```

覆盖健康检查、initialize、19 工具清单与 schema 一致、只读标记一致、`init_project_profile` 对合成工程返回 ok、未知工具不拖垮会话。

## 安全边界

- 写盘工具只允许改 `.stm32_copilot.yaml` 白名单目录与 `/* USER CODE BEGIN/END */` 块内代码；
- `plan_source_edit` 只生成计划不写盘，`apply_source_edit` 前会二次校验 SHA-256；
- 路径经 `path_guard` 统一校验，拒绝 `..`、绝对路径、黑名单目录。
