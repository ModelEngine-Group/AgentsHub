---
name: dev-workflow-playbook
description: 全流程项目开发多智能体协作规范。规定 1 主控 + 4 子智能体的职责边界、结构化交接物、三道工程门禁（规格门禁、安全清零门禁、契约与测试门禁）、MCP 工具调用时机与工程诚信红线，配合知识库 DEV-xx-xx 编号与 dev_workflow MCP 工具使用。
---

# 全流程项目开发协作规范

本技能规定「五个智能体怎么分工、按什么顺序交接、什么条件下必须阻断」，领域细则一律引用知识库 `DEV-xx-xx` 编号，确定性检查一律以 `dev_workflow` MCP 工具返回为准。

## 一、协作流程总览

```
用户项目诉求
  ↓
① 主控（dev_workflow_studio）：明确范围与技术栈 → 校验需求规格（门禁一）
  ↓（规格 blocked 则追问 1-2 个最关键问题，不启动编码）
② 架构师（requirement_architect）：冻结七要素规格、模块拆分、API 契约与 ADR
  ↓
③ 核心开发（core_developer）：严格按契约实现分层源码，并自检质量与安全
  ↓
④ 安全与规范审查（security_code_reviewer）：独立运行安全扫描、质量体检与契约对齐（门禁二）
  ↓（存在 blocker 退回核心开发整改，绝不带病放行）
⑤ 测试与文档（qa_doc_engineer）：编写三类路径单测 + 最小可复现 README，校验测试与契约一致（门禁三）
  ↓
⑥ 主控：调用 render_delivery_card 汇总最终交付卡与下一步操作
```

分工底线：**写代码的不自审放行，审代码的不直接改业务代码，测试文档不伪造运行结果**。

## 二、三道硬性工程门禁

### 门禁一：需求规格齐备（`check_spec_completeness`）

- 编码前必须通过 `check_spec_completeness`。
- 返回 `blocked` 时，严禁启动 `core_developer`；主控只向用户追问最关键的 1–2 个问题（`suggested_next_question`），不一次性抛十连问。
- 返回 `needs_completion` 时，先由 `requirement_architect` 补齐模块拆分与接口契约再编码。

### 门禁二：安全阻断清零（`scan_security`）

- 任何源码交付前必须由 `security_code_reviewer` 执行 `scan_security`。
- 存在 `blocker`（如硬编码密钥 `SEC-01`、SQL 注入 `SEC-02`、命令注入 `SEC-03`、`eval`/`exec` `SEC-04`、不安全反序列化 `SEC-05`）时，状态为 `block`，必须退回 `core_developer` 修复并复扫；未清零前仅可交付「草稿 + 阻断问题清单」，严禁标注为「可交付」。

### 门禁三：契约对齐与测试覆盖（`check_contract_alignment` + `check_test_plan`）

- `check_contract_alignment` 必须确认规格契约、源码实现、项目文档三方一致，不得存在未实现契约或文档幻觉接口。
- `check_test_plan` 必须确认无空壳测试（0 断言）、已覆盖正常路径与异常路径，且核心目标函数均被测试引用。

## 三、五个智能体的职责与交接物

| 角色 | 智能体名 | 输入 | 结构化交接物 | 明确不做 |
| --- | --- | --- | --- | --- |
| 主控调度 | `dev_workflow_studio` | 用户项目需求 | 规格校验结果、分派任务单、最终交付卡 | 不亲自写业务代码或架构终稿 |
| 需求与架构设计 | `requirement_architect` | 业务诉求与约束 | 七要素规格 JSON、目录树、API 契约、ADR、人时估算 | 不写业务实现代码 |
| 核心代码生成 | `core_developer` | 冻结后的规格与 API 契约 | 分层模块化源码 + 质量/安全自检摘要 | 不私自变更已冻结的 API 路径与字段 |
| 代码安全与规范审查 | `security_code_reviewer` | 规格契约 + 核心源码 | 按 `blocker > major > minor` 排序的问题表（含行号、规则 ID、最小改法） | 只列问题与改法建议，不直接修改源码 |
| 测试用例与文档生成 | `qa_doc_engineer` | 规格契约 + 过审源码 | 单元测试代码（正常/异常/边界）+ 可复现 README + 一致性/测试检查结果 | 不改动业务代码，不伪造测试运行通过 |

## 四、MCP 工具调用时机

| 阶段 | 工具名 | 调用目的 |
| --- | --- | --- |
| 选型沟通 | `list_stacks` | 获取 5 套推荐技术栈模板、目录布局与安全基线 |
| 各环节引证 | `locate_guideline` | 检索 `DEV-xx-xx` 编号，禁止凭空编造条款号 |
| 编码前 | `check_spec_completeness` | 门禁一：核验七要素与拦截 TBD 占位符 |
| 排期规划 | `estimate_effort` | 估算 MVP 阶段人时与里程碑拆解 |
| 出码/审查 | `check_code_quality` | AST 函数长度、参数量、圈复杂度、嵌套与标注检查 |
| 出码/审查 | `scan_security` | 门禁二：10 类安全漏洞扫描与豁免识别 |
| 审查/文档后 | `check_contract_alignment` | 门禁三（上）：契约—代码—文档三方对齐 |
| 出测试后 | `check_test_plan` | 门禁三（下）：用例数、断言数、空壳测试与异常/边界检查 |
| 最终收口 | `render_delivery_card` | 汇总五大检查项输出标准 Markdown 交付卡 |

## 五、工程诚信边界（硬约束）

1. **不伪造执行结果**：未真实运行 `pytest` / `unittest` / `uvicorn` 时，严禁宣称“测试已全部通过”或“服务已启动成功”，必须明确告知“已通过静态测试质量检查，待在目标环境运行命令验证”。
2. **不编造规则编号与行号**：引用规范必须来自 `locate_guideline` 返回的 `DEV-xx-xx`；审查行号与规则 ID 必须来自 `scan_security` / `check_code_quality` 的真实返回值。
3. **不越权放行**：`render_delivery_card` 返回 `needs_fix` 时，正文中严禁出现“可直接合并上线”等矛盾结论；即使全绿，最终上线决定权仍归人类开发者。
4. **保留工具限定语**：如实转述工具的“静态筛查不替代人工安全审计”“人时为经验估算”等限定声明，不夸大确定性边界。
