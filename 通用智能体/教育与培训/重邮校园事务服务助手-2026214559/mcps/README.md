# MCP 服务：校园事务工具集

服务名：`cqupt_campus_affairs`。工具全部为确定性实现，只读取本地知识库，不访问网络、不代替用户提交申请。

## 工具清单

| 工具（agent.json 中的 name） | 作用 | 示例参数 |
| --- | --- | --- |
| `locate_service_topic` | 关键词 → `XY-xx-xx` 事务编号 | `{"query":"校园卡 丢失 补办","limit":3}` |
| `get_office_info` | 模拟承办部门、地点与办公时间 | `{"topic_id":"XY-04-02"}` |
| `check_material_list` | 材料清单与常见缺漏 | `{"topic_id":"XY-05-01"}` |
| `get_process_steps` | 分步办理流程 | `{"topic_id":"XY-05-01"}` 或 `{"name":"请假"}` |
| `render_service_card` | 渲染统一事务卡片 | `{"topic_id":"XY-04-02", ...}` |

## 本地运行

```bash
cd mcps
python campus_affairs_mcp.py --selftest
python campus_affairs_mcp.py --transport http --port 8771
```

自检不需要第三方依赖。启动 HTTP 服务前执行 `pip install -r requirements.txt`。
Nexent 同宿主机接入地址：`http://127.0.0.1:8771/mcp`。

## 数据说明

- 事务点来自 `../knowledge/index.json`，流程来自 `../knowledge/processes.json`，与演示站共用同一份数据。
- 所有部门、地点、时间、材料与流程均为**演示数据**，每次输出都带「以学校官方通知为准」标注。
- 工具对未知编号或超范围事项返回显式错误，不编造内容。
