# 运动习惯中断与重启助手

区分完成、错过、未知和计划休息，计算已知计划记录中的完成率，整理常见障碍及相应的“如果……就……”备选行动。结果依据自报记录，由使用者选择符合当前能力的重启安排。

## 运行示例

需要 Python 3.11+，MCP 服务使用 `fastmcp==2.14.7`。示例记录为虚构数据。

```sh
python mcps/server.py --checkins examples/checkins.json --as-of 2026-11-18
python -m unittest discover -s tests
```

示例应得到2次已知计划、完成1次、完成率50%。unknown 与 planned_rest 各1条，均单列。主要障碍为 time，备选方案是事先约定较短活动或下一可行时段。

回顾窗口包含 as_of 当天，默认14天，可设1到90天。日期按本人提供的本地日期处理。相同 ID 且内容一致时去重，冲突记录返回错误。缺少记录的日期保持资料空缺。百分比反映已知计划记录，安排恢复时还需结合实际情况。

## 接入 Nexent

运行 `python mcps/server.py --host 0.0.0.0 --port 8100`，部署到 Nexent 可访问的私有网络。以 `fitness-habit-restart` 注册实际主机的 `http://主机名:8100/mcp` 并扫描工具。

将 `knowledge.md` 导入知识库，配置嵌入模型。导入 `agent-export.zip`，选择语言模型，把知识库检索工具及 search-knowledge-base Skill 的索引名称映射到新知识库，核对工具和两个自定义 Skill 后发布。包内包含检索 Skill 依赖。

试问「请按示例记录，复盘已知完成率、主要障碍和下一步。」

障碍代码支持 time、weather、equipment、motivation、discomfort、other。备选行动需本人确认；出现疼痛或明显不适时，优先暂停相关活动并寻求个体评估。资料与来源见 `knowledge.md`。

## 2026-11-20 审阅修订

checkins 必须使用 json.dumps 编码的 JSON 数组；缺失、类型错误或非法日期返回含记录 ID 的 ValueError 说明，窗口外记录在状态检查前排除。
