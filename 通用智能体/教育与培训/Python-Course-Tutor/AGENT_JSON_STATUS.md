# agent.json 状态：✅ 已由平台正式导出并完成脱敏（验证通过）

## 现状

本目录下 `agent.json` 文件**已正式生成并验证通过**。

- **导出来源**：由本地真实运行的 Nexent 平台服务（`nexent-config` 容器）通过平台原生函数 `export_agent_dict_for_repository_impl` 导出（原始文件留存于 `tests/_raw_export.json`）。
- **生成时间**：2026-11-24 19:33
- **智能体信息**：
  - 智能体名称：`python_course_tutor`（Python 程序设计课程答疑助手）
  - 关联技能：`python-course-tutor`（Skill 包）
  - 关联工具：3 个 MCP 课程工具（`search_course_kb` / `get_course_doc` / `list_course_topics`）
  - 模型：`deepseek-chat`
  - 核心约束与提示词：完整导出，未发生截断。

## 脱敏处理与安全性校验

导出的 JSON 已通过 `tests/sanitize_export.py` 完成标准化脱敏：
1. **租户标识清理**：`tenant_id` 统一置为空字符串 `""`；
2. **作者信息**：`author` 设置为 `"Community Contributor"`；
3. **MCP 服务地址**：URL 替换为可配置占位符 `<YOUR_PYTHON_COURSE_MCP_URL>`，清除容器与本机私有网络信息；
4. **主键解耦**：顶层 `agent_id` 归零（`0`），不携带特定数据库实例主键；
5. **敏感信息扫描**：经全项目密钥正则扫描，API Key、Token、私有 IP 均 **0 命中**。

## 平台验证记录

在平台导出前已完成端到端联调与多轮问答测试：
- 离线测试：57/57 项测试全部 PASS（见 `tests/test_results.json`）；
- 平台端到端问答测试：4 轮实测全部通过（包含 3 轮精准命中知识库并返回官方来源，1 轮超出课程范围正确兜底拒答，详见 `tests/conversation_results.json`）。

本文件可直接用于提交至 `AgentsHub` 仓库。
