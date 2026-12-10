# 健身动作替代助手

在 push、pull、squat、hinge、core、carry 六类动作中，寻找满足已声明器材与约束的候选。结果同时给出被排除动作的缺失器材和冲突标签。器材值为 wall、band、dumbbell，多个值用逗号分隔；空字符串表示无器材。约束值为 no_floor、no_overhead、no_hand_support。

## 运行与复现

需要 Python 3.11+。示例数据为虚构。安装 `fastmcp==2.14.7` 后，在本目录运行以下命令。

```sh
python mcps/server.py --pattern pull --equipment dumbbell --constraints no_floor,no_overhead
python -m unittest discover -s tests
```

应得到哑铃俯身划船。尝试 push 且 equipment 为空、constraints 为 no_floor 时，应得到 no_match，并说明未满足条件。

## 接入 Nexent

运行 `python mcps/server.py --host 0.0.0.0 --port 8097`，将服务部署到 Nexent 可访问的私有网络。以 `fitness-exercise-alternatives` 为名注册实际主机的 `http://主机名:8097/mcp`，扫描并确认 `find_fitness_alternatives`。

将 `knowledge.md` 导入知识库，配置可用的嵌入模型，并确认索引完成。导入 `agent-export.zip` 后，选择本环境可用的语言模型，将知识库检索工具和 search-knowledge-base Skill 中的索引名称改为新知识库。两个自定义 Skill 和原生导出所带的检索 Skill 可按平台提示导入。核对工具绑定后发布。

试问「我需要拉类动作，只有哑铃，想避免地面动作和过头动作。请实际调用工具，用两句话说明替代动作与约束。」

## 适用范围

面向一般成年人的健身安排与记录复盘。工具使用小型演示目录和本人提供的条件，替代后重新选择负荷与幅度，涉及疼痛或受伤时需要个体化评估。基础资料和来源见 `knowledge.md`，可在 Nexent 中检索引用。

## 2026-11-20 审阅修订

返回独立的动作数据副本，排除项同时提供动作 ID、中文名称和原因；提示词仅引用实际存在的字段。
