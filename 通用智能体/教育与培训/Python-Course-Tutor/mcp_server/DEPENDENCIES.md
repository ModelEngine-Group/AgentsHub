# MCP 服务依赖与接入说明

## 1. 依赖（零第三方包）

`mcp_server/` 下两个脚本**只使用 Python 标准库**，不需要 pip 安装任何东西，也不需要联网：

| 模块 | 用途 | 来源 |
| --- | --- | --- |
| `json` / `math` / `re` / `collections` / `dataclasses` / `pathlib` | 索引与 BM25 打分 | 标准库 |
| `http.server` | HTTP 传输（ThreadingHTTPServer / BaseHTTPRequestHandler） | 标准库 |
| `argparse` / `sys` | CLI 与 stdio | 标准库 |

- 已实测环境：Python **3.13.14**（Windows，Git Bash 下调用 `python3`）
- 最低要求：Python **3.9+**（使用了 `from __future__ import annotations` 与 `list[str]` 注解）
- 知识库文件：`../knowledge_base/` 下 6 篇 Markdown + `manifest.json`，运行时按相对路径读取，**只读**，不写文件。
- 服务本身不产生任何网络出站请求，不读取环境变量中的凭据，不记录日志到文件。

> 说明：本实现是 **MCP 协议的精简自包含实现**（JSON-RPC 2.0 + `initialize` / `tools/list` / `tools/call` / `ping` /
> `notifications/*` / `DELETE /mcp` 会话终止）。未引入官方 `mcp` SDK，因为本任务要求"不安装软件"。
>
> **协议版本协商（已按平台实测量身对齐）**：平台容器 `mcp/shared/version.py` 支持
> `2024-11-05 / 2025-03-26 / 2025-06-18 / 2025-11-25`，`LATEST_PROTOCOL_VERSION=2025-11-25`。
> 服务端回显客户端请求的版本（若受支持），否则回退 `2025-03-26`（Streamable HTTP 起始版本）。
> 不再固定返回 `2024-11-05`。
>
> **兼容性已实测（不再是"待平台验证"）**：在 `nexent-runtime` 容器内用平台自带
> `mcp.ClientSession` + `streamablehttp_client` 真实握手，协商版本 `2025-11-25`，
> 15/15 通过（`tests/platform_client_results.json`）；平台 `add_mcp_service()` 健康检查也通过并
> 真实拉取到 3 个工具名。详见 `VALIDATION.md`。

## 2. 本地运行

```bash
# A) stdio 传输（供 MCP 客户端以命令方式拉起）
cd <项目根>/mcp_server
python3 server.py --transport stdio

# B) HTTP 传输（供 Nexent 以 URL 方式接入）
python3 server.py --transport http --host 127.0.0.1 --port 8765
# 健康检查：GET http://127.0.0.1:8765/health
# MCP 端点：POST http://127.0.0.1:8765/mcp
```

Windows + Docker Desktop 场景下，容器访问宿主机需使用 `host.docker.internal`。
接入 URL 形如（**示例，未写入任何真实密钥**）：

```
http://host.docker.internal:8765/mcp
```

## 3. 三个工具

| 工具名 | 入参 | 返回 | 是否带来源 |
| --- | --- | --- | --- |
| `search_course_kb` | `query`(必填), `top_k`(1-5, 默认 3) | 命中章节、片段、BM25 分数 | ✅ 每条含 `sources[].source_file` / `references` / `origin` |
| `get_course_doc` | `doc_id` (KB-01~KB-06) | 完整原文 | ✅ |
| `list_course_topics` | 无 | 6 个主题与文档清单 | ✅ 每项含 `references` |

`tools/call` 的 `structuredContent` 里同样带完整 `sources`，便于智能体在提示词中引用。

## 4. Nexent 平台接入步骤（**已实际执行，2026-11-24**）

平台按 URL 结尾判定传输（`/sse` → SSE，其余 → `streamable-http`），本服务用 `/mcp` 结尾，正确走 Streamable HTTP。

1. 启动本服务：`python3 server.py --transport http --host 0.0.0.0 --port 8765`；
2. 平台 `add_mcp_service(name="python-course-kb", server_url="http://host.docker.internal:8765/mcp", enabled=True)`
   — `skip_health_check=False`，平台用自己的 MCP 客户端真实握手并写入
   `registry_json._toolNames = ['search_course_kb','get_course_doc','list_course_topics']`（mcp_id=5）；
3. `update_tool_list()` 刷新工具目录，3 个工具入库；
4. `SkillService.create_skill_from_file()` 上传 `python-course-tutor.zip`（skill_id=8），
   `create_or_update_skill_instance()` 绑定到智能体（instance_id=8）；
5. `create_agent()` 新建 `agent_id=4`，绑定 3 个工具实例与主模型 `deepseek-chat`；
6. 平台 `POST /agent/run` 真实跑通 3 轮课程问答 + 1 次无关问题；
7. `export_agent_dict_for_repository_impl()` 正式导出并脱敏为 `agent.json`。

> 知识检索走本 MCP 服务的 `search_course_kb` 通道（6 篇文档为本地文件），
> **未使用**平台内置知识库组件 `knowledge_record_t` + ES 索引；若审核要求必须走内置 KB，需另行导入。
> 全部执行证据见 `VALIDATION.md` 与 `tests/` 下的结果文件。

## 5. 安全说明

- 服务不含任何 API Key、令牌、租户标识；接入示例 URL 中也没有查询串凭据；
- 知识库全部为原创内容，官方链接仅作概念出处；
- 单机联调时用 `--host 0.0.0.0` 让本机 Docker 容器经 `host.docker.internal` 访问，
  **未修改任何防火墙或系统安全设置**；`agent.json` 中该地址已替换为占位符。
