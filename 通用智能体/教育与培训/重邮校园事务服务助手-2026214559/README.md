# 重邮校园事务服务助手

面向重庆邮电大学学生的校园事务办事引导智能体，基于 Nexent 平台，完整结合 **MCP + Skill + 知识库** 三要素。

| 项目 | 说明 |
| --- | --- |
| 平台 | Nexent（智能体开发 → 导入 `agent.json`） |
| 分类 | 通用智能体 / 教育与培训 |
| 作者 | 重邮 2026214559 |
| 版本 | 1.0.0 |
| 场景 | 重邮校园事务（模拟手册，非真实规定） |
| 演示站 | `demo/` 目录，纯静态、可独立部署 |

## 设计主张

**先定位事项，再给第一步、材料与承办部门，并明确数据边界**。不承诺审批结果，不代替用户签字提交，不收集敏感信息。
确定性工作交给 MCP（定位、部门、材料、流程、卡片），方法论交给 Skill，办什么交给知识库。

## 三要素分工

| 要素 | 承担职责 | 位置 |
| --- | --- | --- |
| **MCP** | 5 个确定性工具：事项定位、部门查询、材料核对、流程步骤、服务卡片 | `mcps/campus_affairs_mcp.py` + `mcps/campus_affairs_engine/` |
| **Skill** | `campus-service-guide`：场景识别、办理路径、材料规范、隐私与承诺边界 | `skills/campus-service-guide/SKILL.md`（+ 上传用 zip） |
| **知识库** | 5 章手册、30 个编号事务点、8 条常见流程 | `knowledge/index.json`、`processes.json`、`00-*.md` ~ `05-*.md` |

## 目录结构

```text
重邮校园事务服务助手-2026214559/
├── agent.json                  # Nexent 导入文件（6 个工具引用）
├── README.md / CHANGELOG.md
├── skills/
│   ├── campus-service-guide/SKILL.md
│   └── campus-service-guide.zip
├── knowledge/
│   ├── index.json              # 30 个事务点，唯一数据源
│   ├── processes.json          # 8 条常见流程
│   ├── 00-使用说明.md
│   └── 01-*.md ~ 05-*.md
├── mcps/
│   ├── campus_affairs_mcp.py   # MCP 服务 + 离线自检
│   ├── campus_affairs_engine/  # 零依赖引擎
│   ├── requirements.txt / README.md
├── tests/test_campus_affairs.py
├── evaluation/cases.json       # 10 条平台回归用例
├── examples/                   # 3 份事务办理记录
├── demo/                       # 可部署静态演示站
└── tools/build_assets.py
```

## 导入 Nexent

1. 在平台配置对话模型，导入时选定。
2. 智能体开发 → 选择技能 → 构建技能 → 上传 `skills/campus-service-guide.zip`。
3. 部署 MCP（见下节），确认地址可访问。
4. 新建知识库（建议名 `cqupt-campus-affairs`），上传 `knowledge/01-*.md` ~ `05-*.md` 与 `processes.json`。
5. 智能体开发 → 导入 → 上传 `agent.json`。
6. 选择模型；把 `knowledge_base_search.params.index_names` 填为平台返回的知识库 ID；绑定 `cqupt_campus_affairs` MCP；发布。

导入后按 `evaluation/cases.json` 的 10 条用例回归。

## 部署 MCP

```bash
cd mcps
python campus_affairs_mcp.py --selftest                      # 12 项离线自检
pip install -r requirements.txt
python campus_affairs_mcp.py --transport http --port 8771
```

同宿主机接入：`http://127.0.0.1:8771/mcp`，与 `agent.json` 的 `mcp_info` 一致。

## 本地验证与演示

```bash
python tools/build_assets.py
python -m unittest discover -s tests -v
cd demo && python -m http.server 8000
```

演示站用确定性规则复现同一套 Skill 流程，展示事项定位、部门查询、材料核对、流程调用与出处；真实 Nexent 版本由大模型调度同样资源。

## 数据与边界声明

- 部门、地点、办公时间、材料清单、流程、页码均为**教学演示用模拟数据**，不对应学校真实规定。
- 每次回答都带「演示数据，以学校官方通知为准」标注。
- 不承诺审批通过、不预测办理时长、不代替签字提交；不收集身份证号、银行卡号等敏感信息。
- 检索不到依据时明确说明，不编造规定。

## PR 提交信息

- 目标仓库：`https://gitcode.com/ModelEngine/AgentsHub`
- PR 标题：`重邮 2026214559 重邮校园事务服务助手`
- 建议路径：`通用智能体/教育与培训/重邮校园事务服务助手-2026214559/`
- 详细步骤与正文见工作区 `PR提交材料/`。

## 许可证

MIT License。提交即表示同意以该许可证发布。
