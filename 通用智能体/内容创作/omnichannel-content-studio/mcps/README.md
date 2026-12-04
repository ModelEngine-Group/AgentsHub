# MCP 服务说明

`content_studio_mcp.py` 是把 `content_engine/` 暴露为 MCP 工具的薄外壳。规则逻辑全部在 `content_engine/` 内，外壳只负责注册工具、处理异常与选择传输方式。

## 依赖

```
mcp>=1.2.0,<2
```

**必须锁 `<2`**：mcp 2.x 把 `FastMCP` 改名为 `MCPServer` 且参数有变，本服务按 1.x 的 API 编写。装成 2.x 时启动会给出明确提示，不会抛堆栈。

`content_engine/` 本身不依赖任何第三方包，可脱离 MCP 单独导入：

```python
from content_engine import check_spec, check_compliance, score_title
```

## 启动

```bash
python content_studio_mcp.py                          # stdio，默认
python content_studio_mcp.py --transport http --port 8772
python content_studio_mcp.py --transport sse  --port 8772
python content_studio_mcp.py --selftest               # 自检，不需要 mcp 包
```

默认端口 **8772**。换端口不必改代码：`build_server(port)` 会用实际端口生成 `allowed_hosts`，避免 DNS 重绑定保护把请求拦成 421。

跨容器部署时，`allowed_hosts` 中的容器名需要与实际容器名一致，否则同样会被拦。修改点见 `build_server()`。

## 工具清单

| 工具 | 参数 | 返回关键字段 |
| --- | --- | --- |
| `locate_playbook` | `query`, `limit` | `results[].code`、`summary` |
| `check_brief` | `brief` | `verdict`、`missing`、`coverage` |
| `check_platform_spec` | `platform`, `title`, `body`, `tags` | `verdict`、`issues[]`、`stats` |
| `score_title` | `title`, `platform`, `keyword` | `score`、`dimensions[]`、`suggestions` |
| `check_compliance` | `text`, `strict` | `verdict`、`hits[]`、`counts` |
| `check_consistency` | `variants`, `entities`, `key_message`, `cta` | `verdict`、`issues[]`、`coverage` |
| `estimate_reading` | `text`, `platform`, `mode` | `seconds`、`duration`、`advice` |
| `render_distribution_card` | `rows`, `consistency`, `brief` | `status`、`markdown`、`todos` |
| `list_channels` | 无 | `channels[]` |

## 错误处理

所有工具都用 `_guard` 包装，异常转成结构化返回，不会让整轮对话崩掉：

```json
{"error": "未收录的平台：微博。可用：wechat, xiaohongshu, zhihu, douyin, bilibili",
 "error_type": "invalid_argument"}
```

`error_type` 取值为 `invalid_argument`（参数问题，可修正后重试）或 `internal`（内部错误，应提示用户并给替代做法）。

## 自检覆盖

`--selftest` 共 11 项断言，覆盖：

- 9 个工具的主要路径各一项
- 合规豁免（「最后」「第一步」不报绝对化）
- 一致性错别字识别
- 未知平台返回结构化错误

不依赖 `mcp` 包，可在纯标准库环境运行，便于在没有网络的机器上先确认逻辑正常。
