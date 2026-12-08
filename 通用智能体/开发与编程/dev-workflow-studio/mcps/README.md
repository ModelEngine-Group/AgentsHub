# dev_workflow MCP 服务说明

本目录提供「全流程项目开发工作室」的确定性工程校验 MCP 服务，内核 `dev_engine/` 完全基于 Python 标准库实现，无第三方运行时依赖；仅 FastMCP 协议封装层依赖 `mcp>=1.2.0,<2`。

## 暴露的 9 个只读工具

| 工具名 | 主要使用智能体 | 作用 |
| --- | --- | --- |
| `list_stacks` | 主控、架构师 | 列出 5 套推荐技术栈模板、目录结构与安全基线 |
| `locate_guideline` | 全部智能体 | 检索工程方法论知识库，返回 `DEV-xx-xx` 编号 |
| `check_spec_completeness` | 主控、架构师 | 门禁一：校验需求规格七要素与占位符识别 |
| `estimate_effort` | 主控、架构师 | 估算 MVP 阶段人时与里程碑拆解 |
| `check_code_quality` | 核心开发、安全审查 | AST 代码结构与复杂度体检 |
| `scan_security` | 核心开发、安全审查 | 门禁二：10 类安全漏洞静态扫描（含防误报豁免） |
| `check_contract_alignment` | 主控、安全审查、测试文档 | 门禁三（上）：核验契约—源码—文档三方一致性 |
| `check_test_plan` | 主控、测试文档 | 门禁三（下）：检查测试数量、断言、异常/边界覆盖与空壳测试 |
| `render_delivery_card` | 主控、安全审查 | 汇总门禁结果渲染 Markdown 工程交付卡 |

## 本地自检（无需安装 mcp 包）

```bash
cd mcps
python dev_workflow_mcp.py --selftest
```

## 安装依赖并启动服务

```bash
pip install -r requirements.txt

# 方式一：stdio（默认）
python dev_workflow_mcp.py

# 方式二：Streamable HTTP（推荐配合 Nexent 平台使用，默认端口 8776）
python dev_workflow_mcp.py --transport http --port 8776

# 方式三：SSE
python dev_workflow_mcp.py --transport sse --port 8776
```

Nexent 平台接入地址（同宿主机部署）：`http://127.0.0.1:8776/mcp`（跨容器部署时改为容器网络内主机名或宿主机 IP，并通过 `--host 0.0.0.0` 监听）。
