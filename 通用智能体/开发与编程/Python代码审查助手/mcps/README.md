# 代码审查 MCP 服务

给 Nexent 智能体提供两个确定性工具：

| 工具 | 作用 | 返回 |
|---|---|---|
| `lint_code` | 风格 + 正确性 + 性能检查 | 结构化问题清单（行号/规则码/严重度/类别） |
| `security_scan` | 安全专项（注入、命令执行、反序列化、硬编码凭据） | 同上，仅安全类 |

## 特点

- **零依赖可跑**：内置 10 条基于 AST 的规则，不装 ruff/bandit 也有输出
- **有则增强**：检测到 `ruff` / `bandit` 会自动合并结果（同一问题只报一次，`source` 字段标注来源）
- **不执行用户代码**：只做 AST 解析与正则匹配，只把代码写临时文件交给 linter
- **上限保护**：单次 50KB，超过直接报错而不是截断

## 安装

```bash
pip install "mcp>=1.9.2,<2"   # 必需；下界 1.9.2 是 --sse 用到 transport_security 的最低版本
pip install ruff bandit       # 可选，装了检查更全
```

> 不要用 `pip install mcp`：默认会装 2.x，而 2.x 把 `FastMCP` 改名为 `MCPServer`，本服务按 1.x API 编写。

## 运行

```bash
# 方式一：stdio（由调用方拉起进程）
python lint_mcp.py

# 方式二：SSE（常驻服务，供 Nexent 调用）
python lint_mcp.py --sse 8765 --host 0.0.0.0

# 自测（不需要 mcp 包）
python lint_mcp.py --selftest
```

`--host` 默认是 `127.0.0.1`（只允许本机访问）。**要让 Docker 容器接入，必须显式加 `--host 0.0.0.0`**，否则容器连宿主机会被拒绝 —— 详见下一节。

> ⚠️ 监听 `0.0.0.0` 意味着同一网段的其他主机也能访问这个**无鉴权**的服务，并触发本机跑 ruff/bandit 子进程。仅在可信网络使用，或改用 Windows 防火墙限定来源 IP。

自测应输出 9 行用例结果 + 3 行 E999 检查，全部 `problems: 0` 才算正常。其中三类必须成立：

- 「正确代码」`total=0`
- 两个「误报对照」（日志拼接、纯常量拼接）`total=0`
- 「语法错误」在两种模式下都保留 `E999`

## 接入 Nexent（关键）

Nexent 跑在 Docker 容器里，**容器内的 `127.0.0.1` 是容器自己**，不是你的 Windows 主机。所以：

```bash
# 在 Windows 主机上启动（必须绑 0.0.0.0）
python lint_mcp.py --sse 8765 --host 0.0.0.0
```

Nexent 里配置 MCP 时，地址填：

```
http://host.docker.internal:8765/sse
```

**不要填** `http://127.0.0.1:8765/sse` —— 那样连的是容器自己，必然失败。

### 配置路径

智能体开发 → 选择工具 → **MCP 配置** → 添加服务：

| 字段 | 值 |
|---|---|
| 名称 | `code-review-lint` |
| 传输方式 | SSE |
| 地址 | `http://host.docker.internal:8765/sse` |

保存后应能看到 `lint_code` 和 `security_scan` 两个工具。

## 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| 连不上 / 超时 | 地址写成 127.0.0.1 | 改成 `host.docker.internal` |
| 容器连不上（connection refused） | 服务只绑了 `127.0.0.1` | 启动时加 `--host 0.0.0.0` |
| 返回 **421** | MCP SDK 的 DNS 重绑定保护，不认 `host.docker.internal` | 本文件已默认加白名单；如仍报错，设环境变量 `LINT_MCP_ALLOWED_HOSTS=host.docker.internal:*` |
| 连不上 | Windows 防火墙拦了 8765 | 放行 Python 的专用网络入站 |
| 工具列表为空 | 服务没起或端口不对 | 浏览器访问 `http://127.0.0.1:8765/sse` 应返回 400 之类而不是连不上 |
| 返回里带 `TOOL_RUFF` / `TOOL_BANDIT` | 外部 linter 自身执行失败 | **不是"没问题"**，按 message 里的原因修工具或忽略该工具结果 |
| 起服务报 `No module named 'mcp.server.fastmcp'` | 装成了 mcp 2.x | `pip install "mcp>=1.9.2,<2"` |
| 起服务报 `No module named 'mcp.server.transport_security'` | mcp 版本低于 1.9.2 | `pip install -U "mcp>=1.9.2,<2"` |

## 返回示例

```json
{
  "ok": true,
  "language": "python",
  "total": 2,
  "summary": {"high": 1, "medium": 1, "low": 0},
  "issues": [
    {"line": 7, "col": 5, "code": "CWE-89", "severity": "high",
     "category": "security", "message": "SQL 语句由字符串拼接构造…", "source": "builtin"}
  ],
  "note": "内置 AST 规则 + 可选的 ruff/bandit。未执行任何用户代码。"
}
```
