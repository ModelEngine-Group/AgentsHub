# CHANGELOG

## [1.0.0] - 2026-11-24

### 新增功能
- **智能体定义**：新增「Python 程序设计课程答疑助手（Python Course Tutor）」，面向入门学生答疑。
- **三层架构落地**：
  - **知识库（Knowledge Base）**：原创 6 篇课程文档（变量/循环/函数/列表字典/异常文件/常见报错），45 个可检索切片，22 条 Python 官方稳定参考链接（docs.python.org / peps.python.org）。
  - **MCP 服务**：自包含零依赖 BM25 检索引擎，提供 `search_course_kb`、`get_course_doc`、`list_course_topics` 3 个工具，支持 stdio 与 Streamable HTTP 双传输，兼容 Nexent 平台的 `2024-11-05` 至 `2025-11-25` 协议协商。
  - **Skill 包**：`python-course-tutor` 技能包，规范化「先查后答、引用来源、范围外兜底、不代写整份作业」工作流与答案模板。
- **配置与脱敏**：
  - 基于 Nexent 平台真实创建并导出脱敏 `agent.json`（清理 `tenant_id` 与私有网络地址，0 密钥泄漏）。
- **自动化测试与实机验证**：
  - 57 项离线自动化测试全部通过（覆盖知识库、BM25 检索、MCP stdio/HTTP、Skill 完整性、协议版本协商与输入校验）。
  - Nexent 平台端到端 4 轮真实问答测试全部通过（3 轮课程知识精准命中与引用 + 1 轮范围外物理问题规范拒答）。
