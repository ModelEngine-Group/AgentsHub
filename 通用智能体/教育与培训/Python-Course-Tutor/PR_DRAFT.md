# PR 提交说明（可直接用于 GitCode PR 提交）

---

## 标题（按仓库规范 `[new agent] <display_name>` 格式）

```
[new agent] Python 程序设计课程答疑助手（Python Course Tutor）
```

## 目标仓库

```
https://gitcode.com/ModelEngine/AgentsHub
```

建议目录（仓库现有分类）：

```
通用智能体/教育与培训/Python-Course-Tutor/
```

---

## PR 正文内容

### 新增内容

在 `通用智能体/教育与培训/` 下新增智能体 **Python 程序设计课程答疑助手（Python Course Tutor）**，基于 Nexent 平台构建，面向「Python 程序设计」入门课程答疑。

**与作业要求对应**
- **方向**：课程答疑助手（作业指定六类方向之一）；
- **三层能力真实闭环**：同时结合平台 **MCP、Skill、知识库** 三层能力，而非仅使用简单单层工具。

---

### 三层能力架构

1. **知识库（Knowledge Base）**：
   - 原创 6 篇入门课程精选资料（覆盖变量类型、条件循环、函数与作用域、列表/元组/字典、异常与文件、常见错误与调试速查），切分为 45 个结构化可检索章节；
   - 每篇文档附带原创声明与 22 条稳定 Python 官方文档来源（docs.python.org / peps.python.org），详见 `knowledge_base/SOURCES.md`。
2. **MCP 服务**：
   - 纯 Python 自包含 BM25 检索服务（零第三方依赖），暴露 `search_course_kb` / `get_course_doc` / `list_course_topics` 3 个工具；
   - 每次返回均附带结构化 `sources`（文档编号、章节名、知识库相对路径、官方文档稳定 URL、原创标识）；
   - 支持 stdio 与 Streamable HTTP 双传输，兼容 Nexent 平台的 `2024-11-05` 到 `2025-11-25` 协议握手。
3. **Skill 技能包**：
   - `python-course-tutor` 技能包，在智能体决策流中强制「先检索、再作答、必列来源」纪律；
   - 检索无命中时明确声明超出课程知识库范围，严禁凭模型记忆编造 API 或运行结果；
   - 坚持教学辅导边界：给出思路与不超过 8 行的最小示例，不代写整份大作业。

---

### 测试与验证情况

1. **离线测试（57/57 全部 PASS）**：
   - 覆盖知识库完整性（6 项）、检索准确性与原文溯源校验（13 项）、工具边界与空查询防御（6 项）、MCP stdio 与 Streamable HTTP 协议双向往返（10 项）、Skill 包完整性与敏感信息扫描（5 项）、Nexent 客户端版本协商与参数校验（17 项）。
   - 证据详见 `tests/test_results.json` 与 `VALIDATION.md`。
2. **Nexent 平台真实端到端测试（4 轮全部通过）**：
   - 在本地 Nexent 容器组中成功注册 MCP 服务、上传并绑定 Skill 包、关联 3 个课程工具，创建智能体实例；
   - 实测 4 轮问答（涵盖数据类型转换、函数默认参数陷阱、异常捕获与 with open 资源管理，以及 1 轮前沿物理范围外防编造提问）；
   - 测试证明智能体均能精准调用检索工具、答案准确引用官方文档、范围外提问明确规范拒答。证据详见 `tests/conversation_results.json`。

---

### 脱敏说明

- 配置文件 `agent.json` 由 Nexent 平台原生导出，并通过脚本完成标准化脱敏；
- `tenant_id` 已清空，作者标记为 `Community Contributor`；
- MCP 服务地址替换为可配置占位符 `<YOUR_PYTHON_COURSE_MCP_URL>`，未包含任何内网/本机私有地址；
- 全项目经过正则严格扫描，无任何 API Key、Token 或租户凭证泄漏。

---

### 交付文件清单

- `agent.json` —— Nexent 平台导出并脱敏后的配置文件
- `README.md` —— 详细架构、运行指引与对照说明
- `CHANGELOG.md` —— 版本记录
- `DEMO_CASES.md` —— 典型演示用例
- `VALIDATION.md` —— 完整的离线与平台端到端验证报告
- `knowledge_base/` —— 6 篇原创课程 Markdown 文档及元数据
- `mcp_server/` —— 零依赖 BM25 检索服务实现与说明
- `skills/` —— Skill 技能包源码与已打包的 `python-course-tutor.zip`
- `tests/` —— 57 项离线测试套件与平台自动化脚本

> **目录命名说明**：官方标准结构中的 `mcps/`（自定义 MCP 依赖）在本项目中对应 `mcp_server/`，内含服务实现、检索引擎、依赖说明与接入配置示例；`agent.json` 的 `mcp_info` 已声明该服务。为避免重复代码未另建 `mcps/` 目录。`skills/` 目录齐全，含 SKILL.md、references 与可直接上传的 `python-course-tutor.zip`。

---

### Checklist

- [x] agent.json 格式与平台规范一致，JSON 校验通过且脱敏完毕
- [x] 提示词完整，包含角色定位、查验纪律、输出结构与教学边界
- [x] 无 API Key、Token、租户标识等敏感信息（全项目 0 命中）
- [x] 57 项离线自动化测试全部通过
- [x] 已在本地 Nexent 平台完成注册、绑定、导出及 4 轮端到端问答测试
- [x] 同意以仓库开源协议发布
- [x] 本提交为独立新项目，未改动或覆盖既有 PR
